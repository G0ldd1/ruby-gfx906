#pragma once

#include "httplib.h"
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace g9ws {

using Json = nlohmann::ordered_json;
using Socket = httplib::ws::WebSocket;
using Close = httplib::ws::CloseStatus;
using Clock = std::chrono::steady_clock;

inline constexpr size_t message_limit = 4 << 20;
inline constexpr int connection_limit = 4;

struct Error : std::runtime_error {
    const char *code;
    Error(const char *code, const char *message) : std::runtime_error(message), code(code) {}
};

inline Json error(const char *code, const std::string &message, int status = 400, const char *param = nullptr) {
    return {{"type", "error"}, {"status", status},
            {"error", {{"type", status >= 500 ? "server_error" : "invalid_request_error"},
                       {"code", code}, {"message", message}, {"param", param ? Json(param) : Json(nullptr)}}}};
}

inline Json parse_event(const std::string &message) {
    if (message.size() > message_limit) throw Error("message_too_large", "WebSocket message too large");
    Json event = Json::parse(message, [](int depth, Json::parse_event_t, Json &) {
        if (depth > 64) throw Error("invalid_json", "WebSocket event is nested too deeply");
        return true;
    }, false);
    if (!event.is_object() || !event.contains("type") || !event.at("type").is_string())
        throw Error("invalid_event", "Expected a JSON object with an event type");
    return event;
}

inline bool create_body(Json &body) {
    body.erase("type");
    if (body.contains("stream_id") && !body.at("stream_id").is_null())
        throw Error("unsupported_parameter", "Ruby supports the default WebSocket stream");
    if (body.contains("generate") && !body.at("generate").is_boolean())
        throw Error("invalid_request", "generate must be a boolean");
    if (body.contains("store") && !body.at("store").is_null() && !body.at("store").is_boolean())
        throw Error("invalid_request", "store must be a boolean");
    const bool generate = body.value("generate", true);
    body.erase("generate");
    body.erase("stream_id");
    body["stream"] = true;
    if (!generate && (!body.contains("input") || body.at("input").is_null())) body["input"] = Json::array();
    return generate;
}

// The handler thread is the only reader. One joined worker runs the ordinary
// Responses pipeline so the reader can detect Close and EOF during prefill.
class Session {
public:
    // keepalive: after this long without an event a running turn sends one, as SSE does. Codex's idle timer does not count pings.
    explicit Session(Socket &socket, std::chrono::milliseconds keepalive = std::chrono::seconds(15)) : socket_(socket), keepalive_(keepalive) {}
    ~Session() { stop(); }

    std::shared_ptr<std::atomic<bool>> gone = std::make_shared<std::atomic<bool>>(false);

    bool send(const Json &event) {
        if (disconnected_) return false;
        const auto wire = event.dump(-1, ' ', false, Json::error_handler_t::replace);
        last_sent_ = Clock::now();
        if (wire.size() <= message_limit && socket_.send(wire)) return true;
        disconnect();
        return false;
    }

    void set_id(const std::string &id) {
        std::lock_guard<std::mutex> lock(turn_mutex_);
        id_ = id;
    }

    template<class Terminal>
    bool finish(Terminal terminal) {
        std::lock_guard<std::mutex> lock(turn_mutex_);
        if (!active_) return false;
        const bool delivered = !disconnected_ && socket_.is_open() && terminal(cancelled_);
        active_ = false;
        return delivered;
    }

    template<class Create>
    void run(Create create) {
        socket_.set_read_timeout(1);
        const auto deadline = Clock::now() + std::chrono::hours(1);
        auto last_message = Clock::now();
        while (!disconnected_ && Clock::now() < deadline) {
            std::string message;
            const auto result = socket_.read(message);
            if (result == httplib::ws::Fail) break;
            if (result == httplib::ws::Timeout) {
                if (active_) { last_message = Clock::now(); keep_alive(); }
                else if (Clock::now() - last_message >= std::chrono::minutes(5)) break;
                continue;
            }
            if (result != httplib::ws::Text || message.size() > message_limit) {
                disconnect();
                socket_.close(result != httplib::ws::Text ? Close::UnsupportedData : Close::MessageTooBig);
                break;
            }
            last_message = Clock::now();
            try {
                auto event = parse_event(message);
                if (event.at("type") == "response.interrupt") interrupt(event);
                else if (event.at("type") != "response.create")
                    send(error("unsupported_event", "Unsupported WebSocket event"));
                else if (is_active())
                    send(error("response_in_progress", "A response is already running", 409));
                else {
                    const bool generate = create_body(event);
                    if (worker_.joinable()) worker_.join();
                    {
                        std::lock_guard<std::mutex> lock(turn_mutex_);
                        id_.clear();
                        cancelled_ = false;
                        gone->store(false);
                        active_ = true;
                    }
                    worker_ = std::thread([this, create, event = std::move(event), generate]() mutable {
                        try {
                            create(std::move(event), generate, *this);
                        } catch (...) {
                            try {
                                finish([&](bool) { return send(error("server_error", "Responses request failed", 500)); });
                            } catch (...) { disconnect(); }
                        }
                    });
                }
            } catch (const Error &e) {
                send(error(e.code, e.what()));
            }
        }
        stop();
        if (socket_.is_open()) socket_.close(Close::GoingAway);
    }

private:
    void keep_alive() {
        if (keepalive_.count() <= 0 || Clock::now() - last_sent_.load() < keepalive_) return;
        std::lock_guard<std::mutex> lock(turn_mutex_);   // never after the terminal event
        if (active_) send(Json{{"type", "keepalive"}});
    }

    bool is_active() {
        // Wait for a terminal write already in progress before classifying
        // the client's next frame, which may have arrived just after it.
        std::lock_guard<std::mutex> lock(turn_mutex_);
        return active_;
    }

    void interrupt(const Json &event) {
        const auto target = event.value("response_id", Json(nullptr));
        if (!target.is_string() || target.get_ref<const std::string &>().size() > 128)
            throw Error("invalid_request", "response.interrupt requires a response_id");
        std::lock_guard<std::mutex> lock(turn_mutex_);
        if (event.value("mode", Json(nullptr)) != "discard_partial_items" || id_.empty() || target != id_) {
            send(Json{{"type", "response.interrupt.failed"}, {"response_id", target}});
            return;
        }
        if (active_) {
            cancelled_ = true;
            gone->store(true);
        }
        // A late interrupt of the last completed response is idempotent.
        send(Json{{"type", "response.interrupt.accepted"}, {"response_id", target}});
    }

    void disconnect() {
        disconnected_ = true;
        gone->store(true);
    }

    void stop() {
        disconnect();
        if (worker_.joinable()) worker_.join();
    }

    Socket &socket_;
    const std::chrono::milliseconds keepalive_;
    std::atomic<Clock::time_point> last_sent_{Clock::now()};
    std::thread worker_;
    std::atomic<bool> disconnected_{false};
    std::atomic<bool> active_{false};
    std::mutex turn_mutex_;
    std::string id_;
    bool cancelled_ = false;
};

} // namespace g9ws

// Responses state is owned by one server. Never key it by IP, model, prompt or the shared API key.
#pragma once
#include "response_history.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace g9api {

class ResponseState {
    using Json = nlohmann::ordered_json;
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
public:
    struct Limits {
        size_t entries = 256, bytes = 32 << 20;
        size_t session_entries = 32, session_bytes = 4 << 20;
        std::chrono::seconds ttl{900};
    };
    struct Record {
        std::string input, response;
        std::atomic<bool> deleted{false};   // by its owner, not by age or limits
    };
    struct Turn {
        std::string session, parent;
        Json input;
        bool store = false;
        std::shared_ptr<const Record> source;   // the parent as it was read
    };

    explicit ResponseState(bool enabled) : ResponseState(enabled, Limits{}) {}
    ResponseState(bool enabled, Limits limits, std::function<Time()> now = {})
        : enabled_(enabled), limits_(limits), now_(now ? now : Clock::now) {
        if (!limits.entries || !limits.bytes || !limits.session_entries || !limits.session_bytes || limits.ttl.count() <= 0)
            throw std::invalid_argument("invalid Responses state limits");
        // An injected clock is for deterministic tests. Real servers also purge while idle.
        if (enabled && !now) worker_ = std::thread([this] {
            std::unique_lock<std::mutex> lock(mu_);
            while (!stopping_) {
                expire(now_());
                if (entries_.empty()) changed_.wait(lock);
                else { const auto deadline = entries_.front().expires; changed_.wait_until(lock, deadline); }
            }
        });
    }
    ~ResponseState() {
        if (worker_.joinable()) {
            { std::lock_guard<std::mutex> lock(mu_); stopping_ = true; }
            changed_.notify_one();
            worker_.join();
        }
    }
    bool enabled() const { return enabled_; }

    // Expand raw Responses items before the existing converter. Request options, including
    // instructions and tool definitions, belong to this turn only. No write occurs here.
    Turn begin(Json &body, const std::string &session) {
        Turn turn;
        if (!enabled_ || !body.is_object()) return turn;
        auto given = [&](const char *k) { return body.contains(k) && !body.at(k).is_null(); };
        if (given("store") && !body.at("store").is_boolean()) throw StateError(400, "store must be a boolean");
        turn.store = given("store") && body.at("store") == true;
        if (!turn.store && !given("previous_response_id")) return turn;
        if (given("conversation") || given("prompt") || (given("background") && body.at("background") != false))
            throw StateError(400, "conversation, prompt and background execution are unsupported with response state");
        if (given("truncation") && body.at("truncation") != "disabled")
            throw StateError(400, "automatic history truncation is unsupported");
        // OpenAI clients may ask for storage without knowing this header: they get their reply, not stored (store: false).
        if (session.empty() && !given("previous_response_id")) { turn.store = false; return turn; }
        if (!valid_session(session)) throw StateError(400, "state requires one private X-Ruby-Session header (64 lowercase hex digits)");
        if (!given("input") || !(body.at("input").is_string() || body.at("input").is_array()))
            throw StateError(400, "input must be a string or a list of items");
        turn.session = session;
        if (given("previous_response_id")) {
            const auto &id = body.at("previous_response_id");
            if (!id.is_string() || !valid_id(id.get_ref<const std::string &>()))
                throw StateError(400, "invalid previous_response_id");
            turn.parent = id.get<std::string>();
            auto entry = lookup(session, turn.parent);
            const auto history = response_history(Json::parse(entry->input), Json::parse(entry->response).at("output"), limits_.session_bytes);
            response_expand(body, history, turn.parent, limits_.session_bytes);
            turn.source = std::move(entry);
        } else {
            body["input"] = response_history(body.at("input"), Json::array(), limits_.session_bytes);
        }
        if (turn.store) {   // refuse now what finish() could not keep: the record holds the input, and the response repeats the options
            size_t size = std::min<size_t>(64 << 10, limits_.session_bytes / 16);   // room for the reply
            for (const char *k : {"input", "instructions", "tools"}) if (given(k)) size += body.at(k).dump().size();
            if (size > std::min(limits_.bytes, limits_.session_bytes)) throw StateError(413, "request is too large to be stored");
            turn.input = body.at("input");
        }
        return turn;
    }

    void decorate(const Turn &turn, Json &base) const {
        base["store"] = turn.store;
        if (!turn.parent.empty()) base["previous_response_id"] = turn.parent;
    }

    // Publish only fully assembled terminal objects. Byte accounting covers serialized history
    // and reply plus identifier and session. Entry limits separately bound container overhead.
    void finish(const Turn &turn, const Json &reply) {
        if (!enabled_ || !turn.store) return;
        if (!valid_session(turn.session) || !turn.input.is_array() || !reply.is_object() ||
            !reply.contains("status") || (reply.at("status") != "completed" && reply.at("status") != "incomplete") ||
            !reply.contains("output") || !reply.at("output").is_array() || !reply.contains("id") || !reply.at("id").is_string())
            throw StateError(500, "cannot store a nonterminal or malformed response");
        auto id = reply.at("id").get<std::string>();
        if (!valid_id(id)) throw StateError(500, "invalid generated response id");
        auto data = std::make_shared<Record>();
        data->input = turn.input.dump();
        data->response = reply.dump(-1, ' ', false, Json::error_handler_t::replace);
        const size_t size = data->input.size() + data->response.size() + id.size() + turn.session.size();
        if (size > limits_.bytes || size > limits_.session_bytes) throw StateError(413, "response exceeds storage limit");
        std::lock_guard<std::mutex> lock(mu_);
        const auto now = now_();
        expire(now);
        // A client that deleted the parent meanwhile must not get its text back through the child. A parent that only
        // expired or was evicted during a long generation is no reason to lose the reply.
        if (turn.source && turn.source->deleted) missing();
        if (find(turn.session, id) != entries_.end()) throw StateError(409, "response id already exists");
        size_t count = 1, used = size;
        for (const auto &e : entries_) if (same_owner(e.session, turn.session)) { ++count; used += e.size; }
        entries_.push_back({turn.session, std::move(id), now + limits_.ttl, size, std::move(data)});
        bytes_ += size;
        for (auto it = entries_.begin(); count > limits_.session_entries || used > limits_.session_bytes;) {
            if (!same_owner(it->session, turn.session)) { ++it; continue; }
            --count;
            used -= it->size;
            it = remove(it);
        }
        while (entries_.size() > limits_.entries || bytes_ > limits_.bytes) remove(entries_.begin());
        changed_.notify_one();
    }

    Json get(const std::string &session, const std::string &id) {
        return Json::parse(lookup(session, id)->response);
    }
    Json erase(const std::string &session, const std::string &id) {
        std::lock_guard<std::mutex> lock(mu_);
        expire(now_());
        auto it = find(session, id);
        if (it == entries_.end()) missing();
        it->data->deleted = true;
        remove(it);
        return Json{{"object","response.deleted"},{"id",id},{"deleted",true}};
    }

private:
    struct Entry {
        std::string session, id;
        Time expires;
        size_t size;
        std::shared_ptr<Record> data;
    };
    using Entries = std::list<Entry>;
    bool enabled_, stopping_ = false;
    const Limits limits_;
    std::function<Time()> now_;
    std::mutex mu_;
    std::condition_variable changed_;
    Entries entries_;
    size_t bytes_ = 0;
    std::thread worker_;

    static bool valid_session(const std::string &s) {
        return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
    }
    static bool valid_id(const std::string &id) {
        return id.size() > 5 && id.size() <= 128 && id.compare(0,5,"resp_") == 0 &&
               id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",5) == std::string::npos;
    }
    [[noreturn]] static void missing() { throw StateError(404, "response not found or expired"); }
    static bool same_owner(const std::string &a, const std::string &b) {
        // Both session secrets have been validated as exactly 64 bytes.
        unsigned diff = 0;
        for (size_t i=0; i<64; ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
        return diff == 0;
    }
    Entries::iterator find(const std::string &session, const std::string &id) {
        if (enabled_ && valid_session(session) && valid_id(id))
            for (auto it = entries_.begin(); it != entries_.end(); ++it)
                if (it->id == id && same_owner(it->session, session)) return it;
        return entries_.end();
    }
    Entries::iterator remove(Entries::iterator it) {
        bytes_ -= it->size;
        return entries_.erase(it);
    }
    void expire(Time now) {
        while (!entries_.empty() && entries_.front().expires <= now) remove(entries_.begin());
    }
    std::shared_ptr<const Record> lookup(const std::string &session, const std::string &id) {
        std::lock_guard<std::mutex> lock(mu_);
        expire(now_());
        auto it = find(session, id);
        if (it == entries_.end()) missing();
        it->expires = now_() + limits_.ttl;   // in use: it lives on, and the oldest unused goes first
        entries_.splice(entries_.end(), entries_, it);
        return it->data;
    }
};
} // namespace g9api

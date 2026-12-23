#include "g9-responses-ws.h"
#include "response_history.h"

#include <cstdlib>
#include <iostream>

using g9ws::Json;
using Client = httplib::ws::WebSocketClient;
using namespace std::chrono_literals;

static void check(bool pass, const char *what) {
    if (!pass) throw std::runtime_error(what);
}

static Json read(Client &ws) {
    std::string wire;
    check(ws.read(wire) == httplib::ws::Text, "expected a JSON text message");
    return Json::parse(wire);
}

static void send(Client &ws, const Json &event) {
    check(ws.send(event.dump()), "event send");
}

static void error_is(Client &ws, const char *code) {
    const auto event = read(ws);
    check(event.at("type") == "error" && event.at("error").at("code") == code, code);
}

static void configure(Client &ws, const std::string &key) {
    ws.set_bearer_token_auth(key);
    ws.set_connection_timeout(2s);
    ws.set_read_timeout(8s);
    ws.set_write_timeout(3s);
}

static void unit() {
    const auto input = g9api::response_history("hi", Json::array({{{"type", "reasoning"}, {"id", "rs_1"}}}));
    Json body = {{"previous_response_id", "resp_1"}, {"input", Json::array()}, {"instructions", "current"}};
    g9api::response_expand(body, input, "resp_1");
    check(body.at("input") == input && !body.contains("previous_response_id") &&
          body.at("instructions") == "current", "continuation preserves raw items and current options");

    httplib::Server svr;
    std::atomic<bool> disconnected{false};
    svr.set_pre_routing_handler([](const httplib::Request &rq, httplib::Response &res) {
        using Result = httplib::Server::HandlerResponse;
        if (rq.get_header_value("Authorization") == "Bearer fixture") return Result::Unhandled;
        res.status = 401;
        return Result::Handled;
    });
    svr.WebSocket("/v1/responses", [&](const httplib::Request &, g9ws::Socket &ws) {
        g9ws::Session peer(ws, 1500ms);
        peer.run([&](Json body, bool generate, g9ws::Session &turn) {
            turn.set_id("resp_fixture");
            if (generate) {
                turn.send(Json{{"type", "response.created"}});
                const auto deadline = g9ws::Clock::now() + 5s;
                while (!turn.gone->load() && g9ws::Clock::now() < deadline) std::this_thread::sleep_for(1ms);
                if (body.at("input") == "disconnect") disconnected = turn.gone->load();
            }
            turn.finish([&](bool cancelled) {
                return turn.send(Json{{"type", cancelled ? "response.incomplete" : "response.completed"},
                                      {"stream", body.at("stream")}, {"input", body.at("input")}});
            });
        });
    });
    const auto port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "bind test listener");
    std::thread server([&] { svr.listen_after_bind(); });
    struct Stop {
        httplib::Server &svr;
        std::thread &server;
        ~Stop() { svr.stop(); server.join(); }
    } stop{svr, server};
    svr.wait_until_ready();
    const auto url = "ws://127.0.0.1:" + std::to_string(port) + "/v1/responses";

    Client denied(url);
    configure(denied, "incorrect");
    check(denied.connect().status() == 401, "unauthenticated upgrade rejected");

    Client ws(url);
    configure(ws, "fixture");
    check(bool(ws.connect()), "authenticated upgrade");
    check(ws.send("{"), "send malformed JSON");
    error_is(ws, "invalid_event");
    check(ws.send(std::string(70, '[') + std::string(70, ']')), "send nested JSON");
    error_is(ws, "invalid_json");
    send(ws, {{"type", "response.steer"}});
    error_is(ws, "unsupported_event");
    send(ws, {{"type", "response.create"}, {"generate", "false"}});
    error_is(ws, "invalid_request");
    send(ws, {{"type", "response.create"}, {"generate", false}});
    auto warmup = read(ws);
    check(warmup.at("type") == "response.completed" && warmup.at("input").is_array() &&
          warmup.at("stream") == true, "warmup and stream normalization");

    send(ws, {{"type", "response.create"}, {"input", "cancel"}});
    check(read(ws).at("type") == "response.created", "active response started");
    send(ws, {{"type", "response.create"}, {"input", "overlap"}});
    error_is(ws, "response_in_progress");
    send(ws, {{"type", "response.interrupt"}, {"mode", "discard_partial_items"}, {"response_id", "resp_other"}});
    check(read(ws).at("type") == "response.interrupt.failed", "incorrect interrupt target");
    const Json interrupt = {{"type", "response.interrupt"}, {"mode", "discard_partial_items"}, {"response_id", "resp_fixture"}};
    send(ws, interrupt);
    check(read(ws).at("type") == "response.interrupt.accepted", "interrupt acknowledged first");
    check(read(ws).at("type") == "response.incomplete", "interrupt reached worker");
    send(ws, interrupt);
    check(read(ws).at("type") == "response.interrupt.accepted", "late interrupt acknowledges idempotently");

    send(ws, {{"type", "response.create"}, {"input", "quiet"}});
    check(read(ws).at("type") == "response.created", "quiet turn started");
    check(read(ws).at("type") == "keepalive", "a quiet turn sends an event, not only pings");
    send(ws, interrupt);
    Json quiet = read(ws);
    while (quiet.at("type") == "keepalive") quiet = read(ws);
    check(quiet.at("type") == "response.interrupt.accepted" && read(ws).at("type") == "response.incomplete", "quiet turn ended");

    send(ws, {{"type", "response.create"}, {"input", "disconnect"}});
    check(read(ws).at("type") == "response.created", "disconnect fixture started");
    ws.close();
    const auto cleanup_deadline = g9ws::Clock::now() + 2s;
    while (!disconnected && g9ws::Clock::now() < cleanup_deadline) std::this_thread::sleep_for(1ms);
    check(disconnected, "disconnect reached worker");

    Client large(url);
    configure(large, "fixture");
    check(bool(large.connect()), "oversize fixture connected");
    check(large.send(std::string(g9ws::message_limit + 1, ' ')), "send oversized text");
    std::string ignored;
    check(large.read(ignored) == httplib::ws::Fail, "oversized message closed");
}

static Json completed(Client &ws, bool expect_delta) {
    bool created = false;
    bool delta = false;
    int sequence = -1;
    for (int i = 0; i < 2000; ++i) {
        const auto event = read(ws);
        const auto type = event.at("type");
        if (type == "keepalive") continue;
        check(type != "error" && type != "response.failed" && type != "response.incomplete", "unexpected response failure");
        const int next = event.at("sequence_number");
        check(next == sequence + 1, "ordered event sequence");
        sequence = next;
        if (type == "response.created") created = true;
        if (type == "response.output_text.delta") delta = true;
        if (type == "response.completed") {
            check(created && delta == expect_delta, "created and text lifecycle");
            return event.at("response");
        }
    }
    throw std::runtime_error("missing response.completed");
}

static void live(const std::string &port) {
    const char *key = std::getenv("RUBY_API_KEY");
    check(key && *key, "RUBY_API_KEY is required for the opt-in live test");
    const auto url = "ws://127.0.0.1:" + port + "/v1/responses";
    Client denied(url);
    check(denied.connect().status() == 401, "missing key rejected before upgrade");
    Client browser(url, {{"Origin", "http://127.0.0.1"}});
    configure(browser, key);
    check(browser.connect().status() == 403, "browser origin rejected before upgrade");
    Client ws(url);
    configure(ws, key);
    ws.set_read_timeout(40s);
    check(bool(ws.connect()), "live authenticated upgrade");
    send(ws, {{"type", "response.create"}, {"store", false}, {"generate", false}});
    const auto warm = completed(ws, false);
    check(warm.at("output").empty() && warm.at("usage").at("output_tokens") == 0, "warmup uses no generation");
    send(ws, {{"type", "response.create"}, {"store", false}, {"previous_response_id", warm.at("id")},
              {"input", "Reply with only OK."}, {"max_output_tokens", 48}, {"temperature", 0},
              {"reasoning", {{"effort", "none"}}}});
    const auto reply = completed(ws, true);
    check(reply.at("previous_response_id") == warm.at("id") && reply.at("usage").at("output_tokens") > 0,
          "same-socket continuation and usage");
    ws.close();

    Client fresh(url);
    configure(fresh, key);
    check(bool(fresh.connect()), "fresh socket connected");
    send(fresh, {{"type", "response.create"}, {"store", false}, {"previous_response_id", reply.at("id")},
                 {"input", "A different socket"}});
    error_is(fresh, "previous_response_not_found");
}

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--live") live(argv[2]);
        else if (argc == 1) unit();
        else throw std::runtime_error("usage: g9-responses-ws-test [--live PORT]");
        std::cout << "Responses WebSocket checks passed\n";
    } catch (const std::exception &e) {
        std::cerr << "Responses WebSocket check failed: " << e.what() << '\n';
        return 1;
    }
}

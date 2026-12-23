// Native route checks with real cpp-httplib and synthetic loaded entries, no engine or GPU.
#include "ruby-models-api.h"
#include <cassert>
#include <iostream>
#include <thread>

using g9models::json;

static void check(bool keyed) {
    httplib::Server server;
    if (keyed) {
        server.set_pre_routing_handler([](const httplib::Request & req, httplib::Response & res) {
            if (req.get_header_value("Authorization") == "Bearer fixture")
                return httplib::Server::HandlerResponse::Unhandled;
            g9models::error(res, 401, "authentication_error", "invalid API key");
            return httplib::Server::HandlerResponse::Handled;
        });
    }
    auto inventory = json::array({g9models::ready_model("team/a+b", "chat", 8192),
                                  g9models::ready_model("shared", "chat", 8192)});
    const json rag = {{{"id", "shared"}, {"path", "/private/stub.gguf"},
                       {"meta", {{"kind", "embedding"}, {"n_ctx", 1024}, {"n_embd", 128}}}}};
    g9models::append_rag(inventory, rag);
    g9models::routes(server, keyed, inventory);
    server.Get("/v1/models", [](const auto &, auto & res) { res.set_content("legacy", "text/plain"); });

    const int port = server.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(5);
    const httplib::Headers auth{{"Authorization", "Bearer fixture"}};
    auto response = client.Get(g9models::root);
    assert(response && response->status == 401);
    response = client.Get(g9models::root, auth);
    assert(response && response->get_header_value("Cache-Control") == "no-store");
    assert(response->status == (keyed ? 200 : 401));
    if (keyed) {
        const auto body = json::parse(response->body);
        assert(body.at("schema_version") == 1 && body.at("data") == inventory);
        assert(body.at("lifecycle").at("load") == false);
        assert(body.at("lifecycle").at("unload") == false);
        assert(body.at("data")[2].size() == 4);
        assert(response->body.find("/private") == std::string::npos);
        response = client.Get("/ruby/v1/models/team%2Fa%2Bb", auth);
        assert(response && response->status == 200);
        assert(json::parse(response->body).at("model") == inventory[0]);
        response = client.Head(g9models::root, auth);
        assert(response && response->status == 200 && response->body.empty());
        response = client.Get("/ruby/v1/models/shared", auth);
        assert(response && response->status == 409);
        response = client.Get("/ruby/v1/models/unknown", auth);
        assert(response && response->status == 404);
        response = client.Get("/ruby/v1/models?model=ignored", auth);
        assert(response && response->status == 400);
        response = client.Post("/ruby/v1/models/team%2Fa%2Bb/load", auth, "", "application/json");
        assert(response && response->status == 501);
        response = client.Post("/ruby/v1/models/team%2Fa%2Bb/unload", auth, "", "application/json");
        assert(response && response->status == 501);
        response = client.Post("/ruby/v1/models/team%2Fa%2Bb/load", auth, "{}", "application/json");
        assert(response && response->status == 400);
        response = client.Get("/v1/models", auth);
        assert(response && response->status == 200 && response->body == "legacy");
    }
    server.stop();
    worker.join();
}

int main() {
    check(false);
    check(true);
    std::cout << "PASS native model inventory, auth, validation and unsupported lifecycle\n";
}

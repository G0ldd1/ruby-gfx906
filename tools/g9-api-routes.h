#pragma once
#include <utility>

// Central registrations use the same httplib server and its pre-routing auth.
// Handlers own no listener. All request state stays inside the handler.
namespace g9api {
template<class Server>
struct ApiRoutes {
    Server & server;
    template<class Handler> void input_tokens(Handler handler) {
        server.Post("/v1/responses/input_tokens", std::move(handler));
    }
    template<class Handler> void responses(Handler handler) {
        server.Post("/v1/responses", std::move(handler));
    }
};
} // namespace g9api

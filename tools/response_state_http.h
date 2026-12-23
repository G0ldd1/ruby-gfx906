#pragma once
#include "response_state.h"
#include "httplib.h"

namespace g9api {

inline std::string response_session(const httplib::Request &rq) {
    return rq.get_header_value_count("X-Ruby-Session") == 1 ? rq.get_header_value("X-Ruby-Session") : "";
}

// Register on the authenticated server only. GET and DELETE never touch the engine.
inline void response_routes(httplib::Server &server, ResponseState &state) {
    if (!state.enabled()) return;
    const auto handle = [&state](const httplib::Request &rq, httplib::Response &res) {
        res.set_header("Cache-Control", "private, no-store");
        const auto session = response_session(rq);
        const auto id = rq.matches[1].str();
        try {
            auto reply = rq.method == "DELETE" ? state.erase(session, id) : state.get(session, id);
            res.set_content(reply.dump(), "application/json");
        } catch (const StateError &e) {
            res.status = e.status;
            res.set_content(ResponseJson{{"error", {{"message", e.what()}, {"type", "not_found_error"},
                                                    {"code", "response_not_found"}}}}.dump(), "application/json");
        }
    };
    const char *route = R"(/v1/responses/(resp_[A-Za-z0-9_-]{1,123}))";
    server.Get(route, handle);
    server.Delete(route, handle);
}
} // namespace g9api

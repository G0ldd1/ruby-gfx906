#pragma once

#include "httplib.h"
#include <nlohmann/json.hpp>
#include <string>

namespace g9models {

using json = nlohmann::ordered_json;
inline constexpr const char * root = "/ruby/v1/models";
inline constexpr const char * detail = R"(/ruby/v1/models/(.+))";

inline json ready_model(const std::string & id, const char * kind, int context_tokens) {
    return {{"id", id}, {"kind", kind}, {"state", "ready"}, {"context_tokens", context_tokens}};
}

// Copy only public model identities and the typed metadata needed by inventory.
inline void append_rag(json & inventory, const json & legacy) {
    for (const auto & model : legacy) {
        const auto & meta = model.at("meta");
        inventory.push_back(ready_model(model.at("id").get<std::string>(),
            meta.at("kind") == "rerank" ? "rerank" : "embedding", meta.at("n_ctx").get<int>()));
    }
}

inline void reply(httplib::Response & res, int status, const json & body) {
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(body.dump(), "application/json");
}

inline void error(httplib::Response & res, int status, const char * type, const char * message) {
    reply(res, status, {{"error", {{"type", type}, {"message", message}, {"code", status}}}});
}

inline void routes(httplib::Server & server, bool has_key, const json & inventory) {
    // The enclosing server's existing pre-routing hook validates the configured key.
    auto allowed = [has_key](const httplib::Request & req, httplib::Response & res) {
        if (!has_key)
            error(res, 401, "authentication_error", "a configured API key is required");
        else if (req.target.find('?') != std::string::npos || !req.body.empty())
            error(res, 400, "invalid_request_error", "model routes do not accept a query or request body");
        else
            return true;
        return false;
    };
    server.Get(root, [allowed, inventory](const httplib::Request & req, httplib::Response & res) {
        if (allowed(req, res))
            reply(res, 200, {{"schema_version", 1}, {"data", inventory},
                              {"lifecycle", {{"load", false}, {"unload", false}}}});
    });
    server.Get(detail, [allowed, inventory](const httplib::Request & req, httplib::Response & res) {
        if (!allowed(req, res)) return;
        const auto id = req.matches[1].str();
        const json * found = nullptr;
        for (const auto & model : inventory) {
            if (model.at("id") != id) continue;
            if (found) {
                error(res, 409, "invalid_request_error", "model ID is ambiguous");
                return;
            }
            found = &model;
        }
        if (found)
            reply(res, 200, {{"schema_version", 1}, {"model", *found}});
        else
            error(res, 404, "not_found_error", "no such model");
    });
    auto unsupported = [allowed](const httplib::Request & req, httplib::Response & res) {
        if (allowed(req, res))
            error(res, 501, "not_supported_error", "this server loads its models at startup");
    };
    server.Post(root, unsupported);
    server.Post(detail, unsupported);
}

} // namespace g9models

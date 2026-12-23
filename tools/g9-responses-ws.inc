// API81 #5 registration. Keep on the same listener and auth as POST /v1/responses.
const char *ws_switch = getenv("G9_RESPONSES_WS");
const bool ws_requested = ws_switch && std::string(ws_switch) == "1";
const bool ws_enabled = ws_requested && !api_key.empty() && (host == "127.0.0.1" || host == "::1");
if (ws_requested && !ws_enabled)
    fprintf(stderr, "g9-server: Responses WebSocket requires an API key and a numeric loopback bind\n");
std::atomic<int> ws_connections{0};
if (ws_enabled) {
    // cpp-httplib calls this after the common pre-routing auth and before 101.
    svr.set_pre_request_handler([&](const httplib::Request &rq, httplib::Response &res) {
        using Result = httplib::Server::HandlerResponse;
        if (rq.path != "/v1/responses" || !httplib::detail::is_websocket_upgrade(rq))
            return Result::Unhandled;
        if (rq.has_header("Origin"))
            oai_err(res, 403, "Responses WebSocket accepts native clients only");
        else if (rq.has_header("Transfer-Encoding") ||
                 rq.get_header_value("Content-Length", "0") != "0")
            oai_err(res, 400, "WebSocket upgrade may not carry a request body");
        else if (ws_connections.load() >= g9ws::connection_limit)
            oai_err(res, 503, "Responses WebSocket connection limit reached");
        else return Result::Unhandled;
        return Result::Handled;
    });
    svr.set_websocket_max_missed_pongs(2);
    svr.WebSocket("/v1/responses", [&](const httplib::Request &rq, g9ws::Socket &socket) {
        // The definitive admission check covers simultaneous upgrade handshakes.
        struct Admission {
            std::atomic<int> &count;
            int previous = count.fetch_add(1);
            ~Admission() { --count; }
        } admission{ws_connections};
        if (admission.previous >= g9ws::connection_limit) {
            socket.close(g9ws::Close::PolicyViolation, "connection limit reached");
            return;
        }

        std::string last_id;
        json last_history;
#if __has_include("response_state_http.h")
        const std::string session = g9api::response_session(rq);
#else
        (void) rq;
#endif
        try {
            g9ws::Session peer(socket);
            peer.run([&](json body, bool generate, g9ws::Session &peer) {
                g9api::RespItems items;
                Prep p;
                std::string parent;
                const bool store = body.contains("store") && body.at("store") == true;
#if __has_include("response_state_http.h")
                g9api::ResponseState::Turn state_turn;
#endif
                auto reject = [&](const char *code, const std::string &message, int status = 400, const char *param = nullptr) {
                    peer.finish([&](bool cancelled) {
                        return peer.send(cancelled ? g9ws::error("response_cancelled", "Responses request cancelled")
                                                   : g9ws::error(code, message, status, param));
                    });
                };

                try {
                    if (body.contains("previous_response_id") && !body.at("previous_response_id").is_null()) {
                        parent = g9api::str_of(body.at("previous_response_id"), "previous_response_id");
                        if (parent.empty() || parent.size() > 128)
                            throw g9api::bad_request("invalid previous_response_id");
                    }
                    if (!parent.empty() && parent == last_id) {
                        if (store) throw g9api::bad_request("store:true cannot continue an ephemeral WebSocket response");
                        g9api::response_expand(body, last_history, last_id);
                    }
#if __has_include("response_state_http.h")
                    else if (response_state.enabled() && (store || (!parent.empty() && !session.empty()))) {
                        state_turn = response_state.begin(body, session);
                    }
#endif
                    else if (!parent.empty()) throw g9api::StateError(404, "response not found or expired");
                    else if (store) throw g9api::bad_request("WebSocket store:true requires Responses state");

                    // Codex can warm a connection with empty input. Use a placeholder
                    // only for the existing validation/template, never for history.
                    if (!generate && body.at("input") == json::array()) {
                        json check = body;
                        check["input"] = " ";
                        p = prepare_responses(check, items);
                    } else p = prepare_responses(body, items);
                } catch (const g9api::StateError &e) {
                    if (e.status == 404) reject("previous_response_not_found", e.what(), 400, "previous_response_id");
                    else reject("invalid_request", e.what(), e.status);
                    return;
                } catch (const std::exception &e) {
                    reject("invalid_request", e.what());
                    return;
                }
                if (too_long(p)) { reject("context_length_exceeded", too_long_msg(p)); return; }

                const auto id = rand_id("resp_");
                auto base = g9api::resp_object(body, id, alias);
#if __has_include("response_state_http.h")
                response_state.decorate(state_turn, base);
#endif
                if (!parent.empty()) base["previous_response_id"] = parent;
                peer.set_id(id);
                p.g.gone = peer.gone;
                bool terminal_emitting = false;
                items.send = [&](const char *type, const json &event) {
                    return (terminal_emitting || !peer.gone->load() ||
                            std::string_view(type) == "response.created") && peer.send(event);
                };

                auto terminal = [&](g9api::RespItems &out, const char *type, json final) {
                    return peer.finish([&](bool cancelled) {
                        terminal_emitting = true;
                        if (cancelled) {
                            json complete = json::array();
                            for (const auto &item : out.output)
                                if (item.at("status") == "completed") complete.push_back(item);
                            auto interrupted = g9api::resp_done(base, complete, "incomplete", final.at("usage"));
                            interrupted["incomplete_details"]["reason"] = "interrupted";
                            return out.emit("response.incomplete", json{{"response", std::move(interrupted)}});
                        }
                        if (final.at("status") == "failed")
                            return out.emit(type, json{{"response", std::move(final)}});

                        json history;
                        if (!store) {
                            try { history = g9api::response_history(body.at("input"), final.at("output")); }
                            catch (const g9api::StateError &) { /* Over-limit history cannot be continued. */ }
                            catch (const json::exception &) { /* A wire-only UTF-8 replacement cannot be replayed verbatim. */ }
                        }
#if __has_include("response_state_http.h")
                        try { response_state.finish(state_turn, final); }
                        catch (const g9api::StateError &e) {
                            return out.emit("response.failed", json{{"response",
                                g9api::resp_done(base, out.output, "failed", nullptr, e.what())}});
                        }
#endif
                        const bool sent = out.emit(type, json{{"response", std::move(final)}});
#if __has_include("response_state_http.h")
                        if (!sent && state_turn.store) {
                            try { response_state.erase(state_turn.session, id); }
                            catch (const g9api::StateError &) {}
                        }
#endif
                        if (sent) {
                            last_id = history.is_null() ? std::string() : id;
                            last_history = std::move(history);
                        }
                        return sent;
                    });
                };

                if (generate && !peer.gone->load()) {
                    stream_responses(eng, p, base, items, terminal);
                } else if (items.emit("response.created", json{{"response", base}})) {
                    terminal(items, "response.completed", g9api::resp_done(base, json::array(), "completed", response_usage(GenOut{})));
                }
            });
        } catch (...) {
            if (socket.is_open()) socket.close(g9ws::Close::InternalError);
        }
    });
}

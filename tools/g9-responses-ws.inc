    // ======================================================== OpenAI: GET /v1/responses as a WebSocket (G9_RESPONSES_WS=1)
    // Same listener, key check, turn and events as POST /v1/responses.
    std::atomic<int> ws_connections{0};
    if (ws_enabled) {
        // Runs after the key check and before the 101. cpp-httplib keeps only one such hook: a second user joins it here.
        svr.set_pre_request_handler([&](const httplib::Request & rq, httplib::Response & res) {
            using Result = httplib::Server::HandlerResponse;
            if (rq.path != "/v1/responses" || !httplib::detail::is_websocket_upgrade(rq)) return Result::Unhandled;
            if (rq.has_header("Origin")) oai_err(res, 403, "Responses WebSocket accepts native clients only");
            else if (rq.has_header("Transfer-Encoding") || rq.get_header_value("Content-Length", "0") != "0")
                oai_err(res, 400, "WebSocket upgrade may not carry a request body");
            else if (ws_connections.load() >= g9ws::connection_limit) oai_err(res, 426, "Responses WebSocket connection limit reached: use HTTP");   // Codex then does, at once
            else return Result::Unhandled;
            return Result::Handled;
        });
        svr.set_websocket_max_missed_pongs(2);
        svr.WebSocket("/v1/responses", [&](const httplib::Request & rq, g9ws::Socket & socket) {
            struct Admission {   // counts upgrades that arrived at the same moment
                std::atomic<int> & count;
                int previous = count.fetch_add(1);
                ~Admission() { --count; }
            } admission{ws_connections};
            if (admission.previous >= g9ws::connection_limit) {
                socket.close(g9ws::Close::PolicyViolation, "connection limit reached");
                return;
            }
            std::string last_id;   // the last reply of this socket that was not stored: it can be continued here only
            json last_history;
            const std::string session = g9api::response_session(rq);
            try {
                const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
                g9ws::Session peer(socket, std::chrono::seconds(ping));
                peer.run([&](json body, bool generate, g9ws::Session & peer) {
                    ResponsesTurn t;
                    std::string parent;
                    auto reject = [&](const char * code, const std::string & message, int status = 400, const char * param = nullptr) {
                        peer.finish([&](bool cancelled) {
                            return peer.send(cancelled ? g9ws::error("response_cancelled", "Responses request cancelled")
                                                       : g9ws::error(code, message, status, param));
                        });
                    };
                    try {
                        if (body.contains("previous_response_id") && !body.at("previous_response_id").is_null()) {
                            parent = g9api::str_of(body.at("previous_response_id"), "previous_response_id");
                            if (parent.empty() || parent.size() > 128) throw g9api::bad_request("invalid previous_response_id");
                        }
                        if (!parent.empty() && parent == last_id) g9api::response_expand(body, last_history, last_id);
                        else if (!parent.empty() && (!response_state.enabled() || session.empty())) throw g9api::StateError(404, "response not found or expired");
                        t.state = response_state.begin(body, session);   // as over HTTP: what cannot be stored is answered unstored
                        t.body = std::move(body);
                        if (!generate && t.body.at("input") == json::array()) open_response(t);   // a warm-up with nothing to check yet
                        else prepare_responses(rq, t, generate);
                    } catch (const g9api::StateError & e) {
                        if (e.status == 404) reject("previous_response_not_found", e.what(), 400, "previous_response_id");
                        else reject("invalid_request", e.what(), e.status);
                        return;
                    } catch (const compact::Error & e) { reject(e.code, e.what(), e.status); return; }
                    catch (const std::exception & e) { reject("invalid_request", e.what()); return; }
                    if (!t.compact_only && too_long(t.p)) { reject("context_length_exceeded", too_long_msg(t.p)); return; }
                    if (!parent.empty()) t.base["previous_response_id"] = parent;
                    const std::string id = t.base.at("id");
                    auto & items = t.items;
                    peer.set_id(id);
                    t.p.g.gone = peer.gone;
                    bool ending = false;
                    items.send = [&](const char * type, const json & event) {   // an interrupted turn still gets its start and its end
                        return (ending || !peer.gone->load() || std::string(type) == "response.created") && peer.send(event);
                    };
                    auto end = [&](const char * type, const json & final) {
                        return peer.finish([&](bool cancelled) {
                            ending = true;
                            items.disconnected = false;   // set by the event the interrupt held back; a lost socket never gets here
                            if (cancelled)
                                return items.emit("response.incomplete", json{{"response", g9api::resp_interrupted(t.base, items.output, final.at("usage"))}});
                            json history;
                            if (!t.state.store && final.at("status") != "failed") {
                                try { history = g9api::response_history(t.body.at("input"), final.at("output")); }
                                catch (const g9api::StateError &) {}    // too long to be continued
                                catch (const json::exception &) {}      // bytes that are not UTF-8 cannot be replayed as they were
                            }
                            const bool sent = g9api::end_response(response_state, t.state, items, type, final, [] { return true; });
                            if (sent && final.at("status") != "failed") {
                                last_id = history.is_null() ? std::string() : id;
                                last_history = std::move(history);
                            }
                            return sent;
                        });
                    };
                    if (generate) respond(t, end);
                    else if (items.emit("response.created", json{{"response", t.base}}))   // a warm-up: checked, nothing generated
                        end("response.completed", g9api::resp_done(t.base, json::array(), "completed", g9api::responses_usage(0, 0, 0, json::array())));
                });
            } catch (...) {
                if (socket.is_open()) socket.close(g9ws::Close::InternalError);
            }
        });
    } else svr.Get("/v1/responses", [&](const httplib::Request & rq, httplib::Response & res) {
        // Codex set to use WebSockets goes on over HTTP at once after a 426; after a 404 it tries four times first
        const bool upgrade = httplib::detail::is_websocket_upgrade(rq);
        oai_err(res, upgrade ? 426 : 404, upgrade ? "Responses over WebSocket is off (G9_RESPONSES_WS=1): use HTTP" : "no such endpoint: GET /v1/responses");
    });

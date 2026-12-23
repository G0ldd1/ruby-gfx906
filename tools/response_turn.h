// The one end of a Responses turn: whole HTTP replies, SSE streams and WebSockets all publish through finish_turn().
#pragma once
#include "response_state.h"

namespace g9api {

// deliver(final) hands the terminal object to the client and says whether it got there. A completed or length-cut reply is
// stored first (so the id works as soon as the client reads it) and taken back when the client is gone. Failed, cancelled
// and undelivered replies leave nothing. Throws StateError when the reply cannot be stored; nothing was delivered then.
template<class Alive, class Deliver>
bool finish_turn(ResponseState &state, const ResponseState::Turn &turn, const ResponseJson &final, Alive alive, Deliver deliver) {
    const auto &status = final.at("status");
    const bool whole = status == "completed" ||
        (status == "incomplete" && final.at("incomplete_details").at("reason") == "max_output_tokens");   // not an interrupted one
    if (!state.enabled() || !turn.store || !whole) return deliver(final);
    if (!alive()) return false;
    state.finish(turn, final);
    struct Undo {
        ResponseState &state;
        const std::string session, id;
        bool delivered = false;
        ~Undo() {
            if (delivered) return;
            try { state.erase(session, id); } catch (const StateError &) {}   // expired or removed meanwhile
        }
    } undo{state, turn.session, final.at("id").get<std::string>()};
    return undo.delivered = deliver(final);
}
} // namespace g9api

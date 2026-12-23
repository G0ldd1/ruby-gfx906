// CPU fixture for the combined Responses turn: how state, history and the shared end of a turn work together.
#include "response_turn.h"
#include <iostream>
using namespace g9api;
using J = ResponseJson;
static int fails = 0, n = 0;
static void check(bool ok, const char *what) { ++n; if (!ok) { ++fails; std::cout << "FAIL " << what << "\n"; } }
template<class F> static int status_of(F f) { try { f(); } catch (const StateError &e) { return e.status; } return 0; }

int main() {
    using Clock = std::chrono::steady_clock;
    auto now = Clock::time_point{};
    ResponseState state(true, ResponseState::Limits{}, [&] { return now; });
    const std::string own(64, 'a'), other(64, 'b');
    auto yes = [] { return true; };
    auto final_of = [](const char *id, const char *status, J output = J::array(), J reason = nullptr) {
        J r = {{"id", id}, {"status", status}, {"output", output}, {"incomplete_details", nullptr}};
        if (!reason.is_null()) r["incomplete_details"] = J{{"reason", reason}};
        return r;
    };
    auto stored = [&](const char *id) { return status_of([&] { state.get(own, id); }) == 0; };
    auto begin = [&](const char *parent = nullptr, bool store = true) {
        J b = {{"input", "hi"}, {"store", store}};
        if (parent) b["previous_response_id"] = parent;
        return state.begin(b, own);
    };
    auto t = begin();

    bool seen = false;
    check(finish_turn(state, t, final_of("resp_ok", "completed"), yes, [&](const J &) { seen = stored("resp_ok"); return true; }) && seen,
          "the id is valid when the client reads the terminal object");
    check(stored("resp_ok") && status_of([&] { state.get(other, "resp_ok"); }) == 404, "stored for its own session only");
    check(!finish_turn(state, t, final_of("resp_lost", "completed"), yes, [](const J &) { return false; }) && !stored("resp_lost"), "undelivered: taken back");
    bool told = false;
    check(!finish_turn(state, t, final_of("resp_gone", "completed"), [] { return false; }, [&](const J &) { return told = true; }) && !told && !stored("resp_gone"),
          "client gone: neither stored nor sent");
    try { finish_turn(state, t, final_of("resp_throw", "completed"), yes, [](const J &) -> bool { throw std::runtime_error("x"); }); } catch (const std::runtime_error &) {}
    check(!stored("resp_throw"), "delivery threw: taken back");
    check(finish_turn(state, t, final_of("resp_failed", "failed"), yes, [](const J &) { return true; }) && !stored("resp_failed"), "failed: sent, not stored");
    check(finish_turn(state, t, final_of("resp_int", "incomplete", J::array(), "interrupted"), yes, [](const J &) { return true; }) && !stored("resp_int"), "interrupted: sent, not stored");
    check(finish_turn(state, t, final_of("resp_cut", "incomplete", J::array(), "max_output_tokens"), yes, [](const J &) { return true; }) && stored("resp_cut"), "cut by the limit: stored");
    check(finish_turn(state, begin("resp_ok", false), final_of("resp_eph", "completed"), yes, [](const J &) { return true; }) && !stored("resp_eph"), "store false: not stored");

    // the parent goes while the child is being generated
    auto child = begin("resp_ok");
    now += std::chrono::seconds(901);
    check(!stored("resp_ok") && finish_turn(state, child, final_of("resp_child", "completed"), yes, [](const J &) { return true; }) && stored("resp_child"),
          "a parent that only expired does not cost the reply");
    child = begin("resp_child");
    state.erase(own, "resp_child");
    J told_final;
    check(finish_turn(state, child, final_of("resp_late", "completed"), yes, [&](const J &f) { told_final = f; return true; }) && !stored("resp_late") &&
          told_final["store"] == false, "a deleted parent: the reply is told, never stored");

    // history: a call cut by the limit is not replayed; the client's own items always are
    const J cut = J::parse(R"([{"type":"message","status":"incomplete","content":[]},{"type":"function_call","call_id":"c1","arguments":"{\"a","status":"incomplete"},
        {"type":"function_call","call_id":"c2","arguments":"{}","status":"completed"}])");
    auto h = response_history("hi", cut);
    check(h.size() == 3 && h[1]["type"] == "message" && h[2]["call_id"] == "c2", "cut call left out of history");
    J b = {{"previous_response_id", "resp_x"}, {"input", J::parse(R"([{"type":"function_call_output","call_id":"c2","output":"x","status":"incomplete"}])")}};
    response_expand(b, h, "resp_x");
    check(b["input"].size() == 4 && b["input"][3]["type"] == "function_call_output", "new input kept as sent");

    ResponseState off(false);
    J plain = {{"input", "hi"}, {"store", true}};
    check(finish_turn(off, off.begin(plain, ""), final_of("resp_off", "completed"), [] { return false; }, [](const J &) { return true; }), "state off: only delivered");
    std::cout << (fails ? "FAIL" : "PASS") << ": " << n << " turn checks, " << fails << " failed\n";
    return fails != 0;
}

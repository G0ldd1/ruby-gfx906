// CPU test of G9_FAST: which switches, for which model, and that a user's own setting wins.
#include "../src/core/fast.h"
using namespace g9;
static int bad = 0, n = 0;
static void ok(bool v, const char * what) { ++n; if (!v) { ++bad; printf("FAIL %s\n", what); } }
static const char * const ALL[] = {"G9_R3_MOE", "G9_R5_ROUTER", "G9_R6_HC", "G9_R8_FUSE", "G9_R9_VER", "G9_R11_PACK"};
static void clear() { for (auto v : ALL) unsetenv(v); }
static std::string env(const char * v) { const char * x = getenv(v); return x ? x : "-"; }
int main() {
    FastModel q4; q4.qwen4_moe = true; q4.n_embd = 2048; q4.expert_ff = 512; q4.experts_used = 8; q4.gate = GGML_TYPE_Q4_K; q4.down = GGML_TYPE_Q6_K; q4.shared = GGML_TYPE_Q8_0;
    FastModel q5 = q4; q5.gate = GGML_TYPE_Q5_K;
    for (auto & m : {q4, q5}) {
        clear(); fast_apply(m);
        ok(env("G9_R3_MOE") == "3" && env("G9_R8_FUSE") == "1" && env("G9_R9_VER") == "1" && env("G9_R11_PACK") == "1", "the four measured switches");
        ok(env("G9_R5_ROUTER") == "-" && env("G9_R6_HC") == "-", "R5 and R6 stay off");
    }
    clear(); setenv("G9_R9_VER", "0", 1); setenv("G9_R6_HC", "1", 1); fast_apply(q5);
    ok(env("G9_R9_VER") == "0" && env("G9_R6_HC") == "1" && env("G9_R11_PACK") == "1", "a user's setting wins");
    clear(); setenv("G9_R9_VER", "", 1); fast_apply(q5); ok(env("G9_R9_VER") == "1", "an empty setting counts as unset");
    const auto none = [&](FastModel m, const char * what) { clear(); ok(fast_apply(m).empty() && env("G9_R11_PACK") == "-" && env("G9_R8_FUSE") == "-", what); };
    FastModel m = q4; m.qwen4_moe = false; none(m, "another model"); m = q4; m.one_card = false; none(m, "two cards"); m = q4; m.tuned = true; none(m, "expert path set by hand");
    m = q4; m.gate = GGML_TYPE_IQ4_XS; none(m, "an unmeasured quant"); m = q4; m.gate = m.down = GGML_TYPE_Q8_0; none(m, "Q8_0"); m = q4; m.shared = GGML_TYPE_Q5_K; none(m, "a shared expert in Q5_K");
    m = q4; m.n_embd = 2560; none(m, "another width"); m = q4; m.experts_used = 6; none(m, "another expert count"); none(FastModel{}, "nothing known");
    unsetenv("G9_FAST"); ok(!fast_on(), "off by default"); setenv("G9_FAST", "0", 1); ok(!fast_on(), "0 is off"); setenv("G9_FAST", "1", 1); ok(fast_on(), "1 is on");
    printf("%s: %d checks, %d failed\n", bad ? "FAIL" : "PASS", n, bad); return bad != 0;
}

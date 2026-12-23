// CPU test of G9_FAST: which switches, for which model, and that a user's own setting wins.
#include "../src/core/fast.h"
using namespace g9;
static int bad = 0, n = 0;
static void ok(bool v, const char * what) { ++n; if (!v) { ++bad; printf("FAIL %s\n", what); } }
static const char * const ALL[] = {"G9_R3_MOE", "G9_R5_ROUTER", "G9_R6_HC", "G9_R8_FUSE", "G9_R9_VER", "G9_R11_PACK",
    "G9_R12_DOWN", "G9_R13_ATTN", "G9_R13_GDN", "G9_R17_COMMIT", "G9_R17_KV", "G9_R17_ATTN", "G9_R17_HC", "G9_R19_CAP", "G9_R19_IC", "G9_R19_HEAD",
    "G9_R20_ATTN", "G9_R20_GDN", "G9_R22_SEG", "G9_R23_QGRID", "G9_R23_TAIL4", "G9_Q6_FUSE", "G9_Q6_STATIC_PAIR"};
static void clear() { for (auto v : ALL) unsetenv(v); }
static std::string env(const char * v) { const char * x = getenv(v); return x ? x : "-"; }
int main() {
    FastModel q4; q4.qwen4_moe = true; q4.n_embd = 2048; q4.expert_ff = 512; q4.experts_used = 8; q4.n_layer = 40; q4.shared_q8 = 40;
    FastModel q5 = q4, q6 = q4, m4 = q4;   // the layer mixes of the GGUF files
    q4.gate_q4 = 24; q4.gate_q5 = 16; q4.down_q5 = 16; q4.down_q6 = 24;   // UD-Q4_K_XL
    q5.gate_q5 = 32; q5.gate_q6 = 8; q5.down_q6 = 40;                       // UD-Q5_K_XL
    q6.gate_q5 = 16; q6.gate_q6 = 24; q6.down_q6 = 40;                      // UD-Q6_K
    m4.gate_q4 = 24; m4.gate_q5 = 8; m4.down_q5 = 32; m4.down_q6 = 8;       // UD-Q4_K_M
    for (auto & m : {q4, q5}) {
        clear(); fast_apply(m);
        ok(env("G9_R3_MOE") == "3" && env("G9_R8_FUSE") == "1" && env("G9_R9_VER") == "1" && env("G9_R11_PACK") == "1", "the four measured switches");
        for (auto v : ALL) {
            const bool off = !strcmp(v, "G9_R5_ROUTER") || !strcmp(v, "G9_R6_HC") || !strcmp(v, "G9_R17_HC") || !strncmp(v, "G9_Q6_", 6);
            ok(off ? env(v) == "-" : env(v) == (strcmp(v, "G9_R3_MOE") ? "1" : "3"), v);
        }
        ok(fast_apply(m).empty(), "a second engine changes nothing");
    }
    clear(); setenv("G9_R9_VER", "0", 1); setenv("G9_R6_HC", "1", 1); fast_apply(q5);
    ok(env("G9_R9_VER") == "0" && env("G9_R6_HC") == "1" && env("G9_R11_PACK") == "1", "a user's setting wins");
    for (auto v : ALL) if (strcmp(v, "G9_R5_ROUTER")) { clear(); setenv(v, "0", 1); fast_apply(q4); ok(env(v) == "0", "each setting can be turned off alone"); }
    clear(); setenv("G9_R9_VER", "", 1); fast_apply(q5); ok(env("G9_R9_VER") == "1", "an empty setting counts as unset");
    const auto none = [&](FastModel m, const char * what) { clear(); ok(fast_apply(m).empty() && env("G9_R11_PACK") == "-" && env("G9_R8_FUSE") == "-", what); };
    FastModel m = q4; m.qwen4_moe = false; none(m, "another model"); m = q4; m.one_card = false; none(m, "two cards"); m = q4; m.tuned = true; none(m, "expert path set by hand");
    none(q6, "UD-Q6_K"); none(m4, "UD-Q4_K_M"); m = q4; m.gate_q4 = 0; none(m, "another gate type"); m = q5; m.shared_q8 = 39; none(m, "a shared expert not in Q8_0"); m = q5; m.n_layer = 41; none(m, "another layer count");
    m = q4; m.n_embd = 2560; none(m, "another width"); m = q4; m.experts_used = 6; none(m, "another expert count"); none(FastModel{}, "nothing known");
    unsetenv("G9_FAST"); ok(fast_on(), "on by default"); setenv("G9_FAST", "0", 1); ok(!fast_on(), "0 is off"); setenv("G9_FAST", "1", 1); ok(fast_on(), "1 is on");
    printf("%s: %d checks, %d failed\n", bad ? "FAIL" : "PASS", n, bad); return bad != 0;
}

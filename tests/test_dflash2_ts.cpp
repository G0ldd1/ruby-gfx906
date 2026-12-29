// CPU unit test for two-card DFlash-2 tensor split (G9_DFL_TS):
// verifies DFlash2Drafter::split_on() default-off toggle, DFlash2Ctx bounds/reset,
// and two-rank top-K merge tie-breaking equivalence against full-vocab top-K. No GPU needed.
#include "../src/models/muse-glimmer/dflash2.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace g9;

static int ran = 0, bad = 0;

static void check(const char * name, bool ok) {
    ++ran;
    if (ok) printf("  ok   %s\n", name);
    else { ++bad; printf("  FAIL %s\n", name); }
}

static bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

// CPU mirror of dflash2.hip's k_topk_merge (32 candidates -> TOP = 16)
static void topk_merge_ref(const int * cid0, const float * cval0, const int * cid1, const float * cval1,
                           int * out_id, float * out_val) {
    constexpr int TOP = dfl2::TOP;
    float sv[2 * TOP];
    int si[2 * TOP];
    for (int i = 0; i < 2 * TOP; ++i) {
        sv[i] = i < TOP ? cval0[i] : cval1[i - TOP];
        si[i] = i < TOP ? cid0[i]  : cid1[i - TOP];
    }
    for (int i = 0; i < 2 * TOP; ++i) {
        int rank = 0;
        for (int j = 0; j < 2 * TOP; ++j)
            rank += better(sv[j], si[j], sv[i], si[i]) || (j < i && sv[j] == sv[i] && si[j] == si[i]);
        if (rank < TOP) { out_id[rank] = si[i]; out_val[rank] = sv[i]; }
    }
}

int main() {
    // 1. Default off
    unsetenv("G9_DFL_TS");
    check("default unset -> DFlash2Drafter::split_on() is false", !DFlash2Drafter::split_on());
    setenv("G9_DFL_TS", "0", 1);
    check("G9_DFL_TS=0 -> DFlash2Drafter::split_on() is false", !DFlash2Drafter::split_on());
    setenv("G9_DFL_TS", "1", 1);
    check("G9_DFL_TS=1 -> DFlash2Drafter::split_on() is true", DFlash2Drafter::split_on());
    unsetenv("G9_DFL_TS");

    // 2. DFlash2Ctx dual-rank bounds and reset
    DFlash2Ctx ctx;
    ctx.set_bounds({10, 42, 10, 42});
    {
        const auto b = ctx.bounds();
        check("DFlash2Ctx preserves both rank 0 and rank 1 bounds", b.lo == 10 && b.hi == 42 && b.lo1 == 10 && b.hi1 == 42);
    }
    ctx.reset();
    {
        const auto b = ctx.bounds();
        check("DFlash2Ctx::reset clears both rank 0 and rank 1 bounds", b.lo == 0 && b.hi == 0 && b.lo1 == 0 && b.hi1 == 0);
    }

    // 3. k_topk_merge matches full-vocab TOP=16 across ties and NaNs
    constexpr int V = 256, V2 = V / 2, TOP = dfl2::TOP;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = std::cos((float) i * 0.29f) * 4.0f;
    logits[11] = 8.0f;
    logits[V2 + 11] = 8.0f;
    logits[23] = 8.0f;
    logits[V2 + 5] = 11.5f;
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    logits[V2 + 7] = std::numeric_limits<float>::quiet_NaN();

    auto half_topk = [&](int off, int n, int * ids, float * vals) {
        std::vector<std::pair<float, int>> tmp;
        for (int i = 0; i < n; ++i) {
            const float x = logits[off + i];
            if (x == x) tmp.push_back({x, off + i});
        }
        std::sort(tmp.begin(), tmp.end(), [](const auto & a, const auto & b) { return better(a.first, a.second, b.first, b.second); });
        for (int k = 0; k < TOP; ++k) {
            vals[k] = k < (int) tmp.size() ? tmp[k].first : -INFINITY;
            ids[k]  = k < (int) tmp.size() ? tmp[k].second : 0x7fffffff;
        }
    };

    int ref_id[TOP], id0[TOP], id1[TOP], got_id[TOP];
    float ref_v[TOP], v0[TOP], v1[TOP], got_v[TOP];
    half_topk(0, V, ref_id, ref_v);
    half_topk(0, V2, id0, v0);
    half_topk(V2, V2, id1, v1);
    topk_merge_ref(id0, v0, id1, v1, got_id, got_v);

    bool ok = true;
    for (int k = 0; k < TOP; ++k)
        if (got_id[k] != ref_id[k] || got_v[k] != ref_v[k]) ok = false;
    check("two-rank k_topk_merge matches full-vocab TOP=16 with ties and NaNs", ok);

    // 4. Degenerate sentinel padding (-INFINITY, 0x7fffffff) produces deterministic unique slots
    int pad0[TOP], pad1[TOP], pout[TOP];
    float pv0[TOP], pv1[TOP], pvout[TOP];
    for (int k = 0; k < TOP; ++k) {
        pad0[k] = 0x7fffffff; pv0[k] = -INFINITY;
        pad1[k] = 0x7fffffff; pv1[k] = -INFINITY;
    }
    pad0[0] = 7; pv0[0] = 3.0f;
    pad1[0] = 200; pv1[0] = 5.0f;
    topk_merge_ref(pad0, pv0, pad1, pv1, pout, pvout);
    check("k_topk_merge handles -INFINITY sentinel padding deterministically",
          pout[0] == 200 && pvout[0] == 5.0f && pout[1] == 7 && pvout[1] == 3.0f && pout[2] == 0x7fffffff);

    printf("== test_dflash2_ts: %d/%d PASS\n", ran - bad, ran);
    return bad ? 1 : 0;
}

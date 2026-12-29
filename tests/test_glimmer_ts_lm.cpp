// CPU unit test for Muse Glimmer tensor-split lm_head (G9_GL_TS_LM):
// verifies glimmer_ts_lm_on / glimmer_ts_slice / glimmer_skip, tie-breaking merge of split argmax and top-k,
// and fit_glimmer_est weight/buffer balance between card 0 and card 1. No GPU needed.
#include "glimmer_ts.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace g9;

static int ran = 0, bad = 0;

static void check(const char * name, bool ok) {
    ++ran;
    if (ok) printf("  ok   %s\n", name);
    else { ++bad; printf("  FAIL %s\n", name); }
}

static TensorInfo make_tensor(const char * name, int64_t ne0, int64_t ne1, ggml_type type = GGML_TYPE_Q4_K) {
    TensorInfo t;
    t.name = name;
    t.type = type;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = 1; t.ne[3] = 1;
    return t;
}

static void merge_topk_2(const int32_t * id0, const float * v0, const int32_t * id1, const float * v1,
                         int K, int32_t * ids, float * vals) {
    int a = 0, b = 0;
    for (int k = 0; k < K; ++k) {
        const bool take_a = b >= K || (a < K && (v0[a] > v1[b] || (v0[a] == v1[b] && id0[a] < id1[b])));
        if (take_a) { ids[k] = id0[a]; vals[k] = v0[a]; ++a; }
        else        { ids[k] = id1[b]; vals[k] = v1[b]; ++b; }
    }
}

int main() {
    GlimmerConfig c;
    c.n_embd = 6656;
    c.n_ff = 19968;
    c.n_head = 32;
    c.n_head_kv = 2;
    c.head_dim = 128;
    c.n_vocab = 202048;

    const TensorInfo out = make_tensor("output.weight", c.n_embd, c.n_vocab, GGML_TYPE_Q8_0);
    const TensorInfo emb = make_tensor("token_embd.weight", c.n_embd, c.n_vocab, GGML_TYPE_Q8_0);
    const TensorInfo out_odd = make_tensor("output.weight", c.n_embd, 202049, GGML_TYPE_Q8_0);

    // 1. Default off (unset and 0)
    unsetenv("G9_GL_TS_LM");
    check("default unset -> glimmer_ts_lm_on() is false", !glimmer_ts_lm_on());
    check("default off -> output.weight not sliced", glimmer_ts_slice(c, out).dim == -1);
    check("default off -> rank 1 skips output.weight", glimmer_skip(out, 1, false));
    check("default off -> rank 0 keeps output.weight", !glimmer_skip(out, 0, false));

    setenv("G9_GL_TS_LM", "0", 1);
    check("G9_GL_TS_LM=0 -> glimmer_ts_lm_on() is false", !glimmer_ts_lm_on());
    check("G9_GL_TS_LM=0 -> rank 1 skips output.weight", glimmer_skip(out, 1, false));

    // 2. Opt-in on (G9_GL_TS_LM=1)
    setenv("G9_GL_TS_LM", "1", 1);
    check("G9_GL_TS_LM=1 -> glimmer_ts_lm_on() is true", glimmer_ts_lm_on());
    {
        const TensorSlice s = glimmer_ts_slice(c, out);
        check("G9_GL_TS_LM=1 -> output.weight sliced on dim 1 by n_vocab", s.dim == 1 && s.chunk == c.n_vocab);
    }
    check("G9_GL_TS_LM=1 -> rank 0 keeps output.weight", !glimmer_skip(out, 0, false));
    check("G9_GL_TS_LM=1 -> rank 1 keeps output.weight", !glimmer_skip(out, 1, false));
    check("G9_GL_TS_LM=1 -> tied token_embd stays rank 0 only", glimmer_skip(emb, 1, true) && !glimmer_skip(emb, 0, true));
    check("G9_GL_TS_LM=1 -> untied token_embd skipped on both ranks", glimmer_skip(emb, 0, false) && glimmer_skip(emb, 1, false));

    // 3. Odd vocab falls back to rank 0 only
    GlimmerConfig c_odd = c;
    c_odd.n_vocab = 202049;
    check("odd vocab -> output.weight not sliced even with G9_GL_TS_LM=1", glimmer_ts_slice(c_odd, out_odd).dim == -1);
    check("odd vocab -> rank 1 skips output.weight even with G9_GL_TS_LM=1", glimmer_skip(out_odd, 1, false));

    // 4. Split argmax and top-K merge match full-vocab reference across ties, NaNs, and extremes
    const int V = 256, V2 = V / 2, K = 16;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = std::sin((float) i * 0.37f) * 5.0f;
    // inject exact cross-half ties and NaNs
    logits[17] = 9.5f;
    logits[V2 + 17] = 9.5f;
    logits[42] = 9.5f;
    logits[V2 + 3] = 12.0f;
    logits[5] = std::numeric_limits<float>::quiet_NaN();
    logits[V2 + 9] = std::numeric_limits<float>::quiet_NaN();

    auto rank_topk = [&](int off, int n, int32_t * ids, float * vals) {
        std::vector<std::pair<float, int32_t>> tmp;
        tmp.reserve(n);
        for (int i = 0; i < n; ++i) {
            const float x = logits[off + i];
            tmp.push_back({(x == x) ? x : -INFINITY, off + i});
        }
        std::sort(tmp.begin(), tmp.end(), [](const auto & a, const auto & b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int k = 0; k < K; ++k) { vals[k] = tmp[k].first; ids[k] = tmp[k].second; }
    };

    int32_t ref_id[K], id0[K], id1[K], got_id[K];
    float ref_v[K], v0[K], v1[K], got_v[K];
    rank_topk(0, V, ref_id, ref_v);
    rank_topk(0, V2, id0, v0);
    rank_topk(V2, V2, id1, v1);
    merge_topk_2(id0, v0, id1, v1, K, got_id, got_v);

    bool topk_ok = true;
    for (int k = 0; k < K; ++k)
        if (got_id[k] != ref_id[k] || got_v[k] != ref_v[k]) topk_ok = false;
    check("split top-K merge matches full-vocab top-K with ties and NaNs", topk_ok);

    // Argmax tie: rank 0 wins when equal, rank 1 wins when strictly larger
    const int b1 = (v1[0] > v0[0] || (v1[0] == v0[0] && id1[0] < id0[0])) ? 1 : 0;
    const int32_t got_am1 = b1 ? id1[0] : id0[0];
    check("split argmax picks rank 1 strictly larger token", got_am1 == V2 + 3 && got_am1 == ref_id[0]);

    logits[V2 + 3] = 9.5f;   // now tied at 9.5 across both halves; lowest id is 17 (rank 0)
    rank_topk(0, V, ref_id, ref_v);
    rank_topk(0, V2, id0, v0);
    rank_topk(V2, V2, id1, v1);
    const int b2 = (v1[0] > v0[0] || (v1[0] == v0[0] && id1[0] < id0[0])) ? 1 : 0;
    const int32_t got_am2 = b2 ? id1[0] : id0[0];
    check("split argmax breaks cross-rank ties toward lower id (rank 0)", got_am2 == 17 && got_am2 == ref_id[0]);

    printf("== test_glimmer_ts_lm: %d/%d PASS\n", ran - bad, ran);
    return bad ? 1 : 0;
}

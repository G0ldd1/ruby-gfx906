// g9-muse-spec-test TARGET DFLASH [K ...]  (one GPU)
#include "muse_spec.h"
#include "muse_greedy_select.h"
#include <cstring>
#include <limits>
#include "text.h"
#include <cstdio>
using namespace g9;
static void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

static void select_verified_rows() {
    constexpr int vocab = 517, rows = 3;
    std::vector<float> scores(rows * vocab, -1.0f);
    scores[2] = scores[514] = 4.0f;
    scores[vocab + 260] = 6.0f;
    scores[vocab + 259] = scores[vocab + 516] = 5.0f;
    scores[2 * vocab + 4] = std::numeric_limits<float>::quiet_NaN();
    scores[2 * vocab + 516] = std::numeric_limits<float>::infinity();
    DevBuf logits(scores.size() * sizeof(float));
    DevBuf bins(rows * muse_sel_scratch_bytes(vocab)), output(rows * sizeof(MuseSelResult));
    G9_CK(hipMemcpy(logits.p, scores.data(), logits.n, hipMemcpyHostToDevice));
    struct Workspace {
        MuseGreedySel sel;
        ~Workspace() { (void) muse_sel_workspace_teardown(&sel, nullptr); }
    } scratch;
    scratch.sel.scratch = bins.p;
    scratch.sel.scratch_bytes = bins.n;
    scratch.sel.result = output.as<MuseSelResult>();
    scratch.sel.result_rows = rows;
    bins.p = output.p = nullptr;
    MuseSelResult selected[rows];
    try {
        muse_greedy_select_rows(&scratch.sel, logits.as<float>(), vocab, rows, nullptr, selected);
    } catch (...) {
        if (scratch.sel.quarantined) muse_sel_retain_buf(&scratch.sel, logits.p, logits.n);
        throw;
    }
    check(selected[0].best == 2 && selected[0].second == 514 && !selected[0].nonfinite, "cross-block tied row");
    check(selected[1].best == 260 && selected[1].second == 259 && !selected[1].nonfinite, "cross-block runner-up");
    check(selected[2].nonfinite == 2 && selected[2].first_bad == 4, "bad values stay in their own row");
    check(scratch.sel.d2h_bytes == sizeof selected, "batched readback size");
    puts("batched verification selection PASS");
}

// Compare every allocated byte against an independent cache that never
// consumed a rejected row. At position 30 a 16-row ring wraps twice.
static void rollback(int mode) {
    auto init = [&](MuseKvCache &c) {
        if (mode == 0)
            c.init(2, 48, 128);
        else {
            MuseKvPlanes fmt;
            if (mode >= 2)
                fmt.v = MuseKvKind::q8_0;
            if (mode == 3)
                fmt.k = MuseKvKind::q8_0;
            c.init_bounded(2, 48, 128, {true, false}, 16, 16, fmt);
        }
        c.reset(nullptr);
    };
    auto append = [](MuseKvCache &c, int pos, int n) {
        if (!n)
            return;
        for (int l = 0; l < 2; l++) {
            MuseKvSlot slot{};
            c.slot(l, pos, n, nullptr, &slot);
            for (int i = 0; i < n; i++) {
                auto fill = [&](void *p, int stride, int tag) {
                    G9_CK(hipMemsetAsync((char *)p + i * stride, tag + pos + i, stride, nullptr));
                };
                for (int v = 0; v < 2; v++) {
                    auto h = v ? slot.v_pack : slot.k_pack;
                    auto a = v ? slot.v8 : slot.k8;
                    int tag = 1 + 50 * l + 100 * v;
                    if (h)
                        fill(h, 256, tag);
                    else {
                        fill(a.pack_codes, 128, tag);
                        fill(a.pack_scales, 8, tag + 17);
                    }
                }
            }
            c.advance(l, n, nullptr);
        }
    };
    MuseKvCache a, b;
    init(a);
    init(b);
    DevBuf snapshot;
    for (int keep = 1; keep <= 16; keep++) {
        for (auto c : {&a, &b}) {
            c->reset(nullptr);
            append(*c, 0, 16);
            append(*c, 16, 14);
        }
        MuseUndo undo(a, nullptr, 30, 16, &snapshot);
        append(a, 30, 16);
        undo.commit(keep);
        append(b, 30, keep);
        check(a.filled == b.filled && a.phys_hw == b.phys_hw, "bad rollback counters");
        for (int l = 0; l < 2; l++)
            for (int v = 0; v < 2; v++) {
                size_t bytes = (v ? a.v_row_bytes : a.k_row_bytes) * (mode && !l ? 16 : 48);
                std::vector<char> x(bytes), y(bytes);
                G9_CK(hipMemcpy(x.data(), v ? (void *)a.v[l] : (void *)a.k[l], bytes, hipMemcpyDeviceToHost));
                G9_CK(hipMemcpy(y.data(), v ? (void *)b.v[l] : (void *)b.k[l], bytes, hipMemcpyDeviceToHost));
                check(x == y, "rollback bytes differ");
            }
    }
    printf("cache mode=%d rejection lengths 0..15 exact bytes PASS\n", mode);
}
namespace g9 {
// Position the ring immediately before wrap. Compare all 16 candidate
// locations in every plane with feeding just the committed rows.
struct MuseDraftFixture {
    static void run(const char *path) {
        const char * fast = getenv("G9_MUSE_SPEC_FAST");
        MuseDraft d(path, nullptr, fast && !strcmp(fast, "1"));
        constexpr int E = 6656, pos = 2047;
        DevBuf hidden(16 * E * 4);
        std::vector<float> host(16 * E);
        for (size_t i = 0; i < host.size(); ++i)
            host[i] = float(int(i % 127) - 63) / 64;
        G9_CK(hipMemcpy(hidden.p, host.data(), host.size() * 4, hipMemcpyHostToDevice));
        auto feed = [&](int rows, int keep) {
            auto &s = d.state;
            G9_CK(hipMemset(s.ring.p, 0x5a, s.ring.n));
            s.lo = 0;
            s.hi = s.cap = pos;
            for (int l : {2, 14, 26, 38, 50})
                d.capture(l, hidden.as<float>(), rows);
            d.muse_rewind(pos + keep);
            d.feed(pos);
            check(s.hi == pos + keep && s.cap == s.hi && s.lo == s.hi - 2048, "draft frontier");
            std::vector<char> out(80 * 16 * 512);
            for (int i = 0; i < 80; i++) {
                char *p = s.ring.as<char>() + i * 2048 * 512;
                G9_CK(hipMemcpy(out.data() + i * 16 * 512, p, 15 * 512, hipMemcpyDeviceToHost));
                G9_CK(hipMemcpy(out.data() + (i * 16 + 15) * 512, p + 2047 * 512, 512, hipMemcpyDeviceToHost));
            }
            return out;
        };
        for (int keep = 1; keep <= 16; keep++) {
            auto got = feed(16, keep);
            check(got == feed(keep, keep), "draft ring differs after rejection");
        }
        printf("drafter rejection lengths 0..15 at wrap exact bytes PASS\n");
    }
};
} // namespace g9
int main(int argc, char **argv) try {
    if (argc < 3)
        return 2;
    setbuf(stdout, nullptr);
    select_verified_rows();
    for (int i = 0; i < 4; i++)
        rollback(i);
    MuseDraftFixture::run(argv[2]);
    Text tx(argv[1]);
    MuseModel model(argv[1]);
    MuseRunReq req;
    req.ids = tx.tokenize("The capital of France is", true, true);
    req.max_steps = 32;
    req.stop_at = [&](int32_t t) { return tx.is_eog(t); };
    auto baseline = model.run(req);
    check(baseline.ids.size() >= 4, "short baseline");
    printf("baseline %.4f tok/s ids", baseline.ids.size() / baseline.decode_s);
    for (auto id : baseline.ids)
        printf(" %d", id);
    printf(" pending %d\n", baseline.pending);
    req.dflash = argv[2];
    std::vector<int> widths;
    for (int i = 3; i < argc; i++)
        widths.push_back(std::stoi(argv[i]));
    if (widths.empty())
        widths = {4, 6, 8, 12};
    bool pass = true;
    for (int k : widths) {
        req.draft_k = k;
        auto run = model.run(req);
        bool same = run.ids == baseline.ids && run.pending == baseline.pending && run.stop == baseline.stop;
        printf("K=%d identical=%d cycles=%d accepted=%d/%d rejected=%d rate=%.4f verified=%.4f tok/s "
               "speedup=%.3fx ids",
               k, same, run.cycles, run.accepted, run.proposals, run.proposals - run.accepted,
               double(run.accepted) / std::max(1, run.proposals), run.ids.size() / run.decode_s,
               baseline.decode_s / run.decode_s);
        for (auto id : run.ids)
            printf(" %d", id);
        printf(" pending %d\n", run.pending);
        pass &= same;
    }
    // Stop before publishing the third token, including when it is a matched
    // proposal. A fresh bounded request must be independent of all prior runs.
    setenv("G9_MUSE_KV_BOUNDED", "1", 1);
    int calls = 0;
    req.stop_at = [&](int32_t id) {
        check(id == baseline.ids.at(calls), "EOS candidate differs");
        return ++calls == 3;
    };
    auto eos = model.run(req);
    check(eos.ids == std::vector<int32_t>(baseline.ids.begin(), baseline.ids.begin() + 2) &&
              eos.pending == baseline.ids[2] && eos.stop == "end-of-text",
          "EOS rollback");
    req.stop_at = {};
    req.max_steps = 3;
    auto short_run = model.run(req);
    check(short_run.ids == std::vector<int32_t>(baseline.ids.begin(), baseline.ids.begin() + 3) &&
              short_run.pending == baseline.ids[3],
          "max step rollback");
    printf("bounded EOS and max steps PASS\n");
    return pass ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "spec test: %s\n", e.what());
    return 2;
}

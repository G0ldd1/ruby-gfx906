#include "muse_diag.h"
#include "muse_graph.h"
#include <cstring>
#include <cstdlib>

using namespace g9;

static void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

static void fixture() {
    hipStream_t st;
    G9_CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    DevBuf dst(4);
    {
        MuseGraph g;
        g.warm = false;
        bool caught = false;
        try {
            g.submit(0, st, [&] {
                G9_CK(hipMemsetAsync(dst.p, 1, 4, st));
                throw 42;
            });
        } catch (int v) { caught = v == 42; }
        hipStreamCaptureStatus status{};
        G9_CK(hipStreamIsCapturing(st, &status));
        require(caught && status == hipStreamCaptureStatusNone, "capture left stream invalid");
    }
    for (int value : {3, 7}) {
        MuseGraph g;
        g.warm = false;
        for (int i = 0; i < 4; ++i) {
            G9_CK(hipMemsetAsync(dst.p, 0, 4, st));
            g.submit(0, st, [&] { G9_CK(hipMemsetAsync(dst.p, value, 4, st)); });
            G9_CK(hipStreamSynchronize(st));
            int got = 0;
            G9_CK(hipMemcpy(&got, dst.p, 4, hipMemcpyDeviceToHost));
            require(got == value * 0x01010101, "stale replay");
        }
        require(g.captures == 1 && g.replays == 3, "fixture did not replay");
    }
    G9_CK(hipStreamDestroy(st));
    puts("PASS capture exception, stream recovery, replay and request reset");
}

int main(int argc, char ** argv) try {
    fixture();
    if (argc == 1) return 0;
    MuseRunReq req;
    req.ids = {1, 42, 123, 456, 789, 11, 29, 35};
    req.max_steps = 16;
    req.collect_margins = true;
    unsetenv("G9_MUSE_KV_BOUNDED");
    unsetenv("G9_MUSE_GRAPH");
    unsetenv("G9_MUSE_DEV_SELECT");
    MuseRun eager;
    {
        MuseModel model(argv[1]);
        eager = model.run(req);
    }
    setenv("G9_MUSE_GRAPH", "1", 1);
    MuseModel model(argv[1]);
    for (int i = 0; i < 2; ++i) {
        auto r = model.run(req);
        printf("run=%d steps=%zu captures=%d replays=%d bytes=%llu eager=%.4f graph=%.4f tok/s ratio=%.3f\n",
               i, r.ids.size(), r.graph_captures, r.graph_replays, r.decode_selection_bytes,
               eager.ids.size()/eager.decode_s, r.ids.size()/r.decode_s, eager.decode_s/r.decode_s);
        require(r.graph_captures > 0 && r.graph_replays == r.graph_captures * (req.max_steps - 2), "missing replay");
        require(r.decode_selection_bytes == 32 * r.ids.size(), "selection bytes");
        require(r.ids == eager.ids && r.pending == eager.pending && r.ids.size() == size_t(req.max_steps), "id mismatch");
        require(r.decode_margins.size() == r.ids.size() && eager.decode_margins.size() == r.ids.size() &&
                !memcmp(r.decode_margins.data(), eager.decode_margins.data(), r.ids.size()*sizeof(double)), "margin mismatch");
    }
    // A fresh bounded request on the same handle must never launch stale
    // segments from the preceding linear cache, even with the same prompt.
    setenv("G9_MUSE_KV_BOUNDED", "1", 1);
    req.max_steps = 3;
    auto bounded = model.run(req);
    require(!bounded.graph_captures && !bounded.graph_replays && bounded.ids.size() == 3 &&
            std::equal(bounded.ids.begin(), bounded.ids.end(), eager.ids.begin()) &&
            bounded.pending == eager.ids[3], "bounded reset fallback");
    puts("PASS real-model greedy IDs, bitwise margins and bounded reset fallback");
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}

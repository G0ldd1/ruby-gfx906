#pragma once
#include "device.h"
#include <map>

namespace g9 {
// One request, one stream. All layers share scratch in stream order. Dynamic
// KV addresses and prefix-dependent rocBLAS dimensions stay outside capture.
struct MuseGraph {
    DevBuf norm, q, k, v, gate, qn, kn, qr, kr, pos, ao;
    DevBuf cur, pan, ffn_inp, fn, fu, fg, fsw, pfn;
    struct Segment {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ~Segment() {
            if (exec) (void) hipGraphExecDestroy(exec);
            if (graph) (void) hipGraphDestroy(graph);
        }
    };
    std::map<int, Segment> segments;
    bool warm = true, disabled = false;
    int captures = 0, replays = 0;

    bool * poisoned = nullptr;
    void check(hipError_t err) {
        if (err == hipSuccess) return;
        if (poisoned) *poisoned = true;
        throw std::runtime_error(std::string("muse graph: ") + hipGetErrorString(err));
    }

    template<class F>
    void submit(int key, hipStream_t st, F record) {
        if (warm || disabled) return record();
        auto & seg = segments[key];
        if (!seg.exec) {
            auto err = hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed);
            if (err == hipSuccess) {
                try { record(); }
                catch (...) {
                    check(hipStreamEndCapture(st, &seg.graph));
                    throw;
                }
                check(hipStreamEndCapture(st, &seg.graph));
                err = hipGraphInstantiate(&seg.exec, seg.graph, nullptr, nullptr, 0);
            }
            // Only a clean, unsubmitted segment may fall back. A failed
            // launch can have queued work and must abort the entire request.
            if (err != hipSuccess) {
                hipStreamCaptureStatus status{};
                check(hipStreamIsCapturing(st, &status));
                if (status != hipStreamCaptureStatusNone)
                    check(hipErrorInvalidValue);
                (void) hipGetLastError();
                check(hipStreamSynchronize(st));
                fprintf(stderr, "muse: graph unavailable (%s), eager fallback\n", hipGetErrorString(err));
                disabled = true;
                return record();
            }
            ++captures;
        } else ++replays;
        const auto launch = hipGraphLaunch(seg.exec, st);
        if (launch != hipSuccess) {
            check(hipStreamSynchronize(st));
            check(launch);
        }
    }
};
} // namespace g9

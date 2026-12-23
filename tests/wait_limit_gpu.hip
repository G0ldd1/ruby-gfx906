// src/core/wait_limit.h on a card: a wait that is met, one that never is (reported after 1 s), and one after that (gives up
// at once). Needs a free card: run it through gpuq. Exit 0: all as expected. Build (in the dev image):
//   /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx906 --rocm-path=/opt/rocm --hip-link -O3 -std=gnu++17 -Isrc/core \
//     tests/wait_limit_gpu.hip -o wait_limit_gpu -L/opt/rocm/lib -lamdhip64
#include <hip/hip_runtime.h>
#include <chrono>
#include "device.h"
#include "wait_limit.h"

__device__ unsigned long long t_count;

// grid 2: block 1 waits until block 0 has counted; want: how far
__global__ void __launch_bounds__(256) k_wait_test(unsigned long long want, int * out) {
    if (blockIdx.x == 0) { if (threadIdx.x == 0) atomicAdd(&t_count, 1ull); return; }
    if (threadIdx.x == 0) { wait_ge(&t_count, want, WAIT_R6); *out = 1; }
}

int main() {
    setenv("G9_WAIT_LIMIT", "1", 1);
    wait_arm();
    int * out = nullptr;
    G9_CK(hipHostMalloc((void **) &out, sizeof(int), hipHostMallocCoherent | hipHostMallocMapped));
    const auto run = [&](unsigned long long want) {
        *out = 0;
        const auto t0 = std::chrono::steady_clock::now();
        k_wait_test<<<2, 256>>>(want, out);
        G9_CK(hipDeviceSynchronize());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const double a = run(1);
    const bool quiet = !wait_report(g_wait_recs, WAIT_DEVS, stderr) && *out == 1;
    const double b = run(1000);
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    const WaitRec r = g_wait_recs[dev];
    const bool told = wait_report(g_wait_recs, WAIT_DEVS, stderr) && *out == 1 && r.site == WAIT_R6 && r.block == 1 && r.blocks == 2 &&
                      r.have == 2 && r.want == 1000;
    const double c = run(1000);
    const bool ok = quiet && a < 0.9 && told && b > 0.9 && b < 5.0 && c < 0.5 && *out == 1;
    printf("met %.3f s, never met %.3f s, after that %.3f s: %s\n", a, b, c, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

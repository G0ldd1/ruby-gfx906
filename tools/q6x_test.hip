// G9_Q6_EXACT against the stock launches, bit by bit: router, hidden buffers and output for 1..8 columns, then the
// prefill matvecs. ~86 MiB of VRAM, no model file, a few seconds. Exit code 1 on any difference.
//   cmake --build build --target q6x_test && ./build/q6x_test --resources
// Includes the model TU for its private kernels and dispatchers.
// The matvecs still come from g9core's separately compiled mv.hip (-ffp-contract=off).
#include "../src/models/qwen3.8-27b/qwen35.hip"
#include <random>

namespace {
using namespace g9;
constexpr int E = 2048, F = 512, K = 8, NE = 16, NT = 8;
constexpr float scale = 1.13f;
std::mt19937 rng(906);

// Own all allocations until the end of the run. Both Q6 layouts together take 78.75 MiB.
std::vector<DevBuf> buffers;
template<class T> T * alloc(size_t n, const T * src = nullptr) {
    buffers.emplace_back(n * sizeof(T));
    T * p = buffers.back().as<T>();
    if (src) G9_CK(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

struct TestWeights {
    DevMat v4, r11;

    TestWeights(ggml_type type, int k, int n) {
        const bool q6 = type == GGML_TYPE_Q6_K;
        V4Layout L = v4_layout(type, k, n, q6 ? NE : 1);
        // Full row groups and superblocks. Random GGUF bytes cover all codes and signed scales.
        std::vector<uint8_t> raw(L.bytes), packed(L.bytes);
        for (auto & b : raw) b = (uint8_t) rng();
        std::uniform_real_distribution<float> logd(-4.f, -2.f);
        for (size_t i = 0; i < raw.size(); i += L.bs) {
            const float d = std::pow(10.f, logd(rng));
            const ggml_fp16_t bits = ggml_fp32_to_fp16(rng() & 1 ? d : -d);
            memcpy(raw.data() + i + (q6 ? 208 : 0), &bits, sizeof(bits));
        }
        v4_pack(L, raw.data(), packed.data());
        v4 = {L, alloc(L.bytes, packed.data())};
        if (q6) {
            L.r11 = true;
            v4_pack(L, raw.data(), packed.data());
            r11 = {L, alloc(L.bytes, packed.data())};
        }
    }
};

float * random_input(int n, float sigma) {
    std::normal_distribution<float> normal(0, sigma);
    std::vector<float> x(n);
    for (float & v : x) v = normal(rng);
    return alloc(n, x.data());
}

struct Result {
    int * ids = alloc<int>(NT * K);
    float * lg = alloc<float>(NT * 256), * w = alloc<float>(NT * K), * sg = alloc<float>(NT);
    block_q8_1 * h = alloc<block_q8_1>(NT * K * F / 32), * sh = alloc<block_q8_1>(NT * F / 32);
    float * t = alloc<float>(NT * E);
};

// Compare raw bits, including signed zeros and both fp16 fields of every q8_1 block.
int differences(const void * a, const void * b, int words) {
    std::vector<uint32_t> va(words), vb(words);
    G9_CK(hipMemcpy(va.data(), a, words * 4, hipMemcpyDeviceToHost));
    G9_CK(hipMemcpy(vb.data(), b, words * 4, hipMemcpyDeviceToHost));
    int count = 0;
    for (int i = 0; i < words; ++i) count += va[i] != vb[i];
    return count;
}

void resources(const char * name, const void * kernel) {
    hipFuncAttributes a{};
    G9_CK(hipFuncGetAttributes(&a, kernel));
    fprintf(stderr, "%s  VGPRs %d  LDS %zu B  local %zu B\n", name, a.numRegs, (size_t) a.sharedSizeBytes, (size_t) a.localSizeBytes);
}

template<class Run> float median_us(Run run) {
    hipEvent_t start, stop;
    G9_CK(hipEventCreate(&start));
    G9_CK(hipEventCreate(&stop));
    for (int j = 0; j < 5; ++j) run();
    G9_CK(hipGetLastError());
    float ms[50];
    for (float & t : ms) {
        G9_CK(hipEventRecord(start, nullptr));
        run();
        G9_CK(hipEventRecord(stop, nullptr));
        G9_CK(hipGetLastError());
        G9_CK(hipEventSynchronize(stop));
        G9_CK(hipEventElapsedTime(&t, start, stop));
    }
    G9_CK(hipEventDestroy(start));
    G9_CK(hipEventDestroy(stop));
    std::sort(ms, ms + 50);
    return 500.f * (ms[24] + ms[25]);
}
} // namespace

int main(int argc, char ** argv) {
    using namespace g9;
    const bool timed = argc == 2 && !strcmp(argv[1], "--time");   // speeds only when asked: the plain run checks bits
    if (argc == 2 && !strcmp(argv[1], "--resources")) {
        resources("router", (const void *) k_q6x_router);
        resources("gu   1", (const void *) k_q6x_gu<false>);
        resources("down 1", (const void *) k_q6x_down<false>);
        resources("gu  2+", (const void *) k_q6x_gu<true>);
        resources("down 2+", (const void *) k_q6x_down<true>);
    }
    const TestWeights G(GGML_TYPE_Q6_K, E, F), U(GGML_TYPE_Q6_K, E, F), D(GGML_TYPE_Q6_K, F, E);
    const DevMat Sg = TestWeights(GGML_TYPE_Q8_0, E, F).v4, Su = TestWeights(GGML_TYPE_Q8_0, E, F).v4,
                 Sd = TestWeights(GGML_TYPE_Q8_0, F, E).v4;
    const float * x = random_input(NT * E, 0.0625f), * W = random_input(256 * E, 0.25f), * ws = random_input(E, 0.25f);
    auto * zero = alloc<float>(E);
    G9_CK(hipMemset(zero, 0, E * sizeof(float)));
    auto * y = alloc<block_q8_1>(NT * E / 32);
    quantize_q8_1(x, y, E, NT, nullptr);   // common input, already available at layer_moe entry
    auto * rows = alloc<block_q8_1>(NT * K * E / 32);
    float * g = alloc<float>(NT * K * F), * u = alloc<float>(NT * K * F), * dn = alloc<float>(NT * K * E);
    float * fg = alloc<float>(NT * F), * fu = alloc<float>(NT * F), * sd = alloc<float>(NT * E);
    Result ref, got, reader;
    hipStream_t other;
    G9_CK(hipStreamCreateWithFlags(&other, hipStreamNonBlocking));
    bool bad = false;

    for (int nt = 1; nt <= NT; ++nt) {
        const int nz = nt * K;
        auto route = [&](int n, const float * input) {
            k_router_f32<<<dim3((n + 3) / 4, nt), 256>>>(W, input, E, n, ref.lg);
            k_moe_route2<<<nt, 256>>>(ref.lg, n, K, scale, ws, input, E, ref.ids, ref.w, ref.sg);
        };
        auto stock = [&] {
            route(NE, x);
            if (nt > 1)
                k_moe_rows<<<nz, 256>>>((const uint32_t *) y, nullptr, K, q8_bytes(E) / 4, (uint32_t *) rows);
            const auto * src = nt > 1 ? rows : y;
            const int stride = nt > 1 ? E / 32 : 0;
            if (!mv_q8_ids2(G.v4, U.v4, ref.ids, nz, src, stride, g, u, F, nullptr) &&
                !(mv_q8_ids(G.v4, ref.ids, nz, src, stride, g, F, nullptr) &&
                  mv_q8_ids(U.v4, ref.ids, nz, src, stride, u, F, nullptr)))
                throw std::runtime_error("stock gate/up unavailable");
            k_swiglu_q8<<<dim3(F / 256, nz), 256>>>(g, u, F, F, ref.h);
            if (!mv_q8_ids(D.v4, ref.ids, nz, ref.h, F / 32, dn, E, nullptr))
                throw std::runtime_error("stock down unavailable");
            if (nt > 1 || !mv_q8_pair(Sg, y, fg, Su, y, fu, nullptr)) {
                mv_q8(Sg, 0, y, E / 32, fg, F, nt, nullptr);
                mv_q8(Su, 0, y, E / 32, fu, F, nt, nullptr);
            }
            k_swiglu_q8<<<dim3(F / 256, nt), 256>>>(fg, fu, F, F, ref.sh);
            mv_q8(Sd, 0, ref.sh, F / 32, sd, E, nt, nullptr);
            k_moe_out<<<dim3(E / 256, nt), 256>>>(dn, K, E, ref.w, nullptr, sd, ref.sg, ref.t, E);
        };
        auto fused = [&] {
            q6x_router(nt, W, x, NE, got.lg, scale, ws, got.ids, got.w, got.sg, 0, nullptr);
            q6x_moe(nt, G.r11, U.r11, D.r11, Sg, Su, Sd, got.ids, got.w, got.sg, y, got.h, got.sh, got.t, nullptr);
        };
        auto route_diff = [&](const Result & r, int n) {
            return differences(ref.lg, r.lg, nt * n) + differences(ref.ids, r.ids, nz)
                 + differences(ref.w, r.w, nz) + differences(ref.sg, r.sg, nt);
        };
        G9_CK(hipMemset(got.t, 0xff, nt * E * 4));
        G9_CK(hipMemset(got.h, 0xff, nz * q8_bytes(F)));
        G9_CK(hipMemset(got.sh, 0xff, nt * q8_bytes(F)));
        float stock_us = 0, fused_us = 0;
        if (timed) stock_us = median_us(stock), fused_us = median_us(fused);
        else {
            stock();
            G9_CK(hipGetLastError());
            fused();
            G9_CK(hipGetLastError());
            G9_CK(hipDeviceSynchronize());
        }
        const int dt = differences(ref.t, got.t, nt * E);
        const int dh = differences(ref.h, got.h, nz * q8_bytes(F) / 4) + differences(ref.sh, got.sh, nt * q8_bytes(F) / 4);
        int dr = route_diff(got, NE);
        // Full router on both counter banks. Poison the outputs to catch missed writes.
        const float * probe = nt == 1 ? zero : x;  // 256-way tie, then random logits
        route(256, probe);
        G9_CK(hipMemset(got.ids, 0xff, nz * sizeof(int)));
        G9_CK(hipMemset(reader.ids, 0xff, nz * sizeof(int)));
        G9_CK(hipDeviceSynchronize());
        q6x_router(nt, W, probe, 256, got.lg, scale, ws, got.ids, got.w, got.sg, 0, nullptr);
        q6x_router(nt, W, probe, 256, reader.lg, scale, ws, reader.ids, reader.w, reader.sg, 64, other);
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(other));
        dr += route_diff(got, 256) + route_diff(reader, 256);
        printf("%d cols  ", nt);
        if (dt || dh || dr) {
            printf("t: %d differing floats, h: %d differing words, router: %d differing words", dt, dh, dr);
            bad = true;
        } else printf("identical");
        if (timed) printf("  stock %.2f us  fused %.2f us", stock_us, fused_us);
        puts("");
    }
    G9_CK(hipStreamDestroy(other));

    // One 8-row prefill item at a nonzero expert offset, for both input lengths.
    mv_set_mmq_k(true);
    const int item[] = {(8 << 16) | (NE - 1), 0};
    const int * it = alloc(2, item);
    for (const TestWeights * w : {&G, &U, &D}) {
        const auto * src = w == &D ? ref.h : y;
        const int n = (int) w->v4.L.N, ys = (int) w->v4.L.K / 32;
        G9_CK(hipMemset(got.t, 0xff, 8 * n * sizeof(float)));
        if (!mv_mmq_items(w->v4, it, 1, src, ys, ref.t, n, nullptr) ||
            !mv_mmq_items(w->r11, it, 1, src, ys, got.t, n, nullptr))
            throw std::runtime_error("Q6_K MMQ disabled");
        G9_CK(hipGetLastError());
        const int diff = differences(ref.t, got.t, 8 * n);
        if (diff) {
            fprintf(stderr, "MMQ %s: %d differing floats\n", w == &G ? "gate" : w == &U ? "up" : "down", diff);
            bad = true;
        }
    }
    buffers.clear();
    return bad ? 1 : 0;
}

// Muse Glimmer 1.5 vision encoder test (src/text/glimmer_vision.cpp), CPU only.
//
//   g++ -O3 -fopenmp -march=native -std=c++17 -Isrc/text src/text/glimmer_vision.cpp tests/test_glimmer_vision.cpp -o test_glimmer_vision
//   ./test_glimmer_vision /path/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf [--size WxH] [--threads N] [--dump out.f32] [--ref ref.f32]
//
// Checks: the GGUF binds completely (every tensor used, none missing), the preprocessing sizes match mtmd's
// muse_glimmer_grid_size, a synthetic image encodes to [n, 6656] finite rows, twice bit-identically. --dump
// writes the rows (raw f32) and the synthetic RGB (<out>.rgb) for a parity run against llama.cpp mtmd; --ref
// compares against such a reference dump (cosine per row, max abs diff).
#include "glimmer_vision.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (cond) {                                            \
            printf("  ok    " __VA_ARGS__);                    \
        } else {                                               \
            printf("  FAIL  " __VA_ARGS__);                    \
            ++g_fail;                                          \
        }                                                      \
        printf("\n");                                          \
    } while (0)

static std::vector<uint8_t> synthetic_rgb(int w, int h) {
    std::vector<uint8_t> img((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t * p = &img[((size_t) y * w + x) * 3];
            const double cx = x - w / 2.0, cy = y - h / 2.0;
            p[0] = (uint8_t) (255.0 * x / (w - 1));                                       // red: horizontal ramp
            p[1] = (uint8_t) (255.0 * y / (h - 1));                                       // green: vertical ramp
            p[2] = (uint8_t) (127.5 + 127.5 * std::sin(std::sqrt(cx * cx + cy * cy) / 6.0)); // blue: rings
            if ((x / 32 + y / 32) % 2 == 0 && x > w / 4 && x < 3 * w / 4 && y > h / 4 && y < 3 * h / 4)
                p[0] = p[1] = p[2] = 255;                                                 // a white checker
        }
    return img;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s mmproj.gguf [--size WxH] [--threads N] [--dump out.f32] [--ref ref.f32] [--dump-dir dir] [--fp32-acts] [--fp32-patch] [--max-tokens N]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    int W = 256, H = 256;
    g9::GlimmerVisionEncoder::Options opt;
    opt.verbose = true;
    std::string dump, ref;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--size" && i + 1 < argc) sscanf(argv[++i], "%dx%d", &W, &H);
        else if (a == "--threads" && i + 1 < argc) opt.n_threads = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
        else if (a == "--fp32-acts") opt.bf16_activations = false;
        else if (a == "--fp32-patch") opt.f16_patch_embd = false;
        else if (a == "--max-tokens" && i + 1 < argc) opt.max_tokens = atoi(argv[++i]);
        else if (a == "--dump-dir" && i + 1 < argc) {
            // intermediates as <dir>/<name>.f32, for a parity diff against mtmd's cb_eval tensors (first encode only)
            const std::string dir = argv[++i];
            auto done = std::make_shared<bool>(false);
            opt.debug = [dir, done](const char * name, const float * d, int rows, int cols) {
                if (*done) return;
                std::ofstream(dir + "/" + name + ".f32", std::ios::binary).write((const char *) d, (size_t) rows * cols * sizeof(float));
                if (std::string(name) == "projected") *done = true;
            };
        }
    }

    printf("[probe]\n");
    const std::string ptype = g9::GlimmerVisionEncoder::probe_projector_type(path);
    CHECK(ptype == "muse-glimmer-1.5", "projector type '%s'", ptype.c_str());

    printf("[preprocess sizes]\n");
    {
        struct Case { int w, h, max_tok, patch_hw, ew, eh; };
        const Case cases[] = {
            {256, 256, 1024, 28, 280, 280},      // 9.14 patches a side: 9 and 10 tie on aspect, the larger wins
            {896, 896, 1024, 28, 896, 896},
            {1920, 1080, 1024, 28, 1176, 672},   // 42x24 = 1008 <= 1024
            {100, 3000, 1024, 28, 112, 3024},    // 4x108 = 432 tokens: the aspect ratio picks the rounding
            {640, 480, 256, 56, 672, 504},       // video frame: 12x9, exact 4:3
        };
        for (const Case & c : cases) {
            int ow, oh;
            g9::GlimmerVisionEncoder::grid_size(c.w, c.h, c.patch_hw, c.max_tok, ow, oh);
            const int toks = (ow / c.patch_hw) * (oh / c.patch_hw);
            CHECK(ow == c.ew && oh == c.eh && toks <= c.max_tok, "%dx%d (cap %d, %d px) -> %dx%d (%d tokens)",
                  c.w, c.h, c.max_tok, c.patch_hw, ow, oh, toks);
        }
        // a flat image stays flat through the Lanczos resize
        std::vector<uint8_t> flat((size_t) 300 * 200 * 3, 77);
        const auto r = g9::GlimmerVisionEncoder::resize_lanczos(flat.data(), 300, 200, 280, 252);
        bool same = r.size() == (size_t) 280 * 252 * 3;
        for (uint8_t v : r) same = same && v == 77;
        CHECK(same, "Lanczos keeps a flat 300x200 image flat at 280x252");
    }

    printf("[load]\n");
    const auto t0 = std::chrono::steady_clock::now();
    g9::GlimmerVisionEncoder enc(path, opt);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto & hp = enc.hparams();
    printf("  %s: %d layers, d=%d ff=%d heads=%d patch=%d merge=%d pos_grid=%d proj=%d eps=%g mean=%.2f std=%.2f\n",
           hp.projector_type.c_str(), hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.patch_size, hp.n_merge,
           hp.pos_grid, hp.proj_dim, hp.eps, hp.mean[0], hp.std[0]);
    CHECK(enc.n_tensors_file() == 810 && enc.n_tensors_bound() == enc.n_tensors_file(),
          "tensors bound %zu / in file %zu (0 missing, 0 unmatched), %.2f GiB mapped, load %.0f ms",
          enc.n_tensors_bound(), enc.n_tensors_file(), enc.weight_bytes() / 1073741824.0, load_ms);
    CHECK(hp.n_layer == 50 && hp.n_embd == 1536 && hp.n_ff == 8960 && hp.n_head == 16 && hp.patch_size == 14 &&
          hp.n_merge == 2 && hp.proj_dim == 6656 && hp.pos_grid == 32, "ViT-G/14 hparams as expected");

    printf("[encode %dx%d synthetic RGB, CPU]\n", W, H);
    const auto img = synthetic_rgb(W, H);
    const int expect_n = enc.n_output_tokens(W, H);
    auto out = enc.encode_rgb(img.data(), W, H);
    size_t n_bad = 0;
    double sum = 0, sum2 = 0;
    float mn = INFINITY, mx = -INFINITY;
    for (float v : out.embd) {
        if (!std::isfinite(v)) { ++n_bad; continue; }
        sum += v; sum2 += (double) v * v;
        mn = std::min(mn, v); mx = std::max(mx, v);
    }
    const double mean = sum / out.embd.size(), sd = std::sqrt(std::max(0.0, sum2 / out.embd.size() - mean * mean));
    printf("  input %dx%d -> resized %dx%d -> grid %dx%d\n", W, H, out.in_w, out.in_h, out.nx, out.ny);
    CHECK(out.n_tokens == expect_n && out.n_embd == 6656 && out.embd.size() == (size_t) out.n_tokens * out.n_embd,
          "shape [%d, %d] (expected [%d, 6656])", out.n_tokens, out.n_embd, expect_n);
    CHECK(n_bad == 0, "all %zu values finite (%zu NaN/Inf)", out.embd.size(), n_bad);
    printf("  stats: mean %.5f  std %.5f  min %.4f  max %.4f\n", mean, sd, mn, mx);
    printf("  row 0 [0:6]: %.5f %.5f %.5f %.5f %.5f %.5f\n", out.embd[0], out.embd[1], out.embd[2], out.embd[3], out.embd[4], out.embd[5]);
    CHECK(sd > 1e-3, "rows are not constant (std %.4g)", sd);
    // different rows for different image content
    {
        double d = 0;
        const size_t last = (size_t) (out.n_tokens - 1) * out.n_embd;
        for (int e = 0; e < out.n_embd; ++e) d += std::fabs(out.embd[e] - out.embd[last + e]);
        CHECK(d > 0, "first and last rows differ (L1 %.3f)", d);
    }
    printf("  elapsed: preprocess %.1f ms, encode %.0f ms (cold page cache possible)\n", out.preprocess_ms, out.encode_ms);

    auto out2 = enc.encode_rgb(img.data(), W, H);
    const bool same = out2.embd == out.embd;
    CHECK(same, "second encode bit-identical (warm: encode %.0f ms)", out2.encode_ms);

    if (!dump.empty()) {
        std::ofstream(dump, std::ios::binary).write((const char *) out.embd.data(), out.embd.size() * sizeof(float));
        std::ofstream(dump + ".rgb", std::ios::binary).write((const char *) img.data(), img.size());
        printf("  dumped %s (%d x %d f32) and %s.rgb (%dx%d RGB)\n", dump.c_str(), out.n_tokens, out.n_embd, dump.c_str(), W, H);
    }
    if (!ref.empty()) {
        std::ifstream f(ref, std::ios::binary | std::ios::ate);
        const size_t n = f ? (size_t) f.tellg() / sizeof(float) : 0;
        CHECK(n == out.embd.size(), "reference %s has %zu floats (expected %zu)", ref.c_str(), n, out.embd.size());
        if (n == out.embd.size()) {
            std::vector<float> r(n);
            f.seekg(0);
            f.read((char *) r.data(), n * sizeof(float));
            // The reference disagrees with itself: mtmd CPU flash-attn on vs off (F16 vs F32 K/V) gives avg cosine
            // 0.99941, 9/1008 rows < 0.99, 2 < 0.95 on 1280x720, because a few tokens carry massive activations
            // (|x| ~2e5 in layer 49) that amplify rounding. So judge the average and the share of outlier rows.
            double cmin = 1, cavg = 0, maxd = 0, rn = 0, dn = 0;
            int below = 0;
            for (int t = 0; t < out.n_tokens; ++t) {
                double ab = 0, aa = 0, bb = 0;
                for (int e = 0; e < out.n_embd; ++e) {
                    const double a = out.embd[(size_t) t * out.n_embd + e], b = r[(size_t) t * out.n_embd + e];
                    ab += a * b; aa += a * a; bb += b * b;
                    maxd = std::max(maxd, std::fabs(a - b));
                    dn += (a - b) * (a - b); rn += b * b;
                }
                const double c = ab / std::sqrt(aa * bb + 1e-30);
                cmin = std::min(cmin, c);
                cavg += c / out.n_tokens;
                below += c < 0.99;
            }
            printf("  vs reference: cosine avg %.6f min %.6f, rows < 0.99: %d/%d, max |diff| %.4g, rel L2 %.4g\n",
                   cavg, cmin, below, out.n_tokens, maxd, std::sqrt(dn / rn));
            CHECK(cavg > 0.999 && below <= out.n_tokens / 50 + 1, "parity: avg cosine > 0.999 and <= 2%% of rows below 0.99");
        }
    }

    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}

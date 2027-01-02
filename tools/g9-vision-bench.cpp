// g9-vision-bench MODEL.gguf MMPROJ.gguf [--runs N] [--threads N] [--save-rows FILE] [--rows FILE] IMAGE...
// The image encoder alone, for any model whose pictures go through mtmd (Qwen, Gemma 4, Inkling). MODEL gives the vocabulary
// and the width only: its weights are not read, so the card holds nothing but the encoder.
// Every picture is prepared and encoded N times (default 5), one at a time. G9_VISION_GPU picks the encoder's device.
// --save-rows: writes the pictures' rows (int64 count, floats; one record a picture). --rows: compares with such a file, pictures in
// the same order: the relative error is |rows - file| / |file| over a picture.
// scripts/vision-bench.py runs this with G9_VISION_PROF=1 and 2 and prints the tables.
#include "text.h"
#include "vision.h"
#include "chat.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace g9;
using clk = std::chrono::steady_clock;

static std::string slurp(const std::string & f) {
    std::ifstream in(f, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + f);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// the decoder's width, from the model file's header
static int width(const std::string & path) {
    gguf_context * g = gguf_init_from_file(path.c_str(), {true, nullptr});
    if (!g) throw std::runtime_error("cannot read " + path);
    int n = 0;
    const int64_t a = gguf_find_key(g, "general.architecture");
    const int64_t k = a < 0 ? -1 : gguf_find_key(g, (std::string(gguf_get_val_str(g, a)) + ".embedding_length").c_str());
    if (k >= 0) n = (int) gguf_get_val_u32(g, k);
    gguf_free(g);
    if (n <= 0) throw std::runtime_error(path + " has no embedding_length");
    return n;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

static int run(int argc, char ** argv) {
    std::vector<std::string> pos;
    std::string save, rows;
    int runs = 5, threads = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool val = a == "--runs" || a == "--threads" || a == "--save-rows" || a == "--rows";
        if (val && i + 1 >= argc) throw std::runtime_error(a + " needs a value");
        if (a == "--runs") runs = std::max(1, atoi(argv[++i]));
        else if (a == "--threads") threads = std::max(1, atoi(argv[++i]));
        else if (a == "--save-rows") save = argv[++i];
        else if (a == "--rows") rows = argv[++i];
        else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
        else pos.push_back(a);
    }
    if (pos.size() < 3) {
        fprintf(stderr, "usage: g9-vision-bench MODEL.gguf MMPROJ.gguf [--runs N] [--threads N] [--save-rows FILE] [--rows FILE] IMAGE...\n");
        return 1;
    }
    Text tx(pos[0]);
    const int E = width(pos[0]);
    Vision vis(pos[1], tx, threads);
    vis.cache_max = 0;
    std::ofstream out;
    std::ifstream ref;
    if (!save.empty()) { out.open(save, std::ios::binary); if (!out) throw std::runtime_error("cannot write " + save); }
    if (!rows.empty()) { ref.open(rows, std::ios::binary); if (!ref) throw std::runtime_error("cannot read " + rows); }
    // which attention and product kernels ran: ggml-cuda counts the launches of its gfx906 ones
    int64_t (*launches)(int) = nullptr;
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(vis.encoder_backend()))
        launches = (int64_t (*)(int)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "g9_vit_launches");
    const bool prof = std::getenv("G9_VISION_PROF") != nullptr;
    for (size_t p = 2; p < pos.size(); ++p) {
        const std::vector<std::string> bytes = {slurp(pos[p])};
        const std::string name = pos[p].substr(pos[p].rfind('/') + 1);
        const auto cp = tx.chat_params({{"user", std::string(vis.marker()) + "Describe this picture."}}, true, false);
        std::vector<double> all, enc;
        std::vector<float> got;
        const int64_t a0 = launches ? launches(0) : 0, m0 = launches ? launches(1) : 0, n0 = launches ? launches(2) : 0;
        int64_t a1 = a0, m1 = m0, n1 = n0;
        for (int r = 0; r < runs; ++r) {
            if (prof) fprintf(stderr, "G9_VISION_PROF picture run=%d %s\n", r, name.c_str());
            const auto t0 = clk::now();
            auto segs = vis.segments(cp, bytes, E);
            all.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            enc.push_back(vis.encode_ms);
            if (r == 0 && launches) { a1 = launches(0); m1 = launches(1); n1 = launches(2); }
            std::vector<float> now;
            for (auto & s : segs) if (s.image) now.insert(now.end(), s.embd.begin(), s.embd.end());
            if (r > 0 && (now.size() != got.size() || memcmp(now.data(), got.data(), now.size() * 4) != 0))
                printf("note %s: run %d gave other bits than run 0\n", name.c_str(), r);
            got.swap(now);
        }
        // the first run also makes buffers: it is printed apart
        std::vector<double> a2(all.begin() + (runs > 1), all.end()), e2(enc.begin() + (runs > 1), enc.end());
        printf("picture %s: %zu rows, %s, first %.1f ms, median %.1f ms, encoder %.1f ms (%.1f to %.1f)", name.c_str(), got.size() / E,
               vis.encoder_backend(), all[0], median(a2), median(e2), *std::min_element(e2.begin(), e2.end()), *std::max_element(e2.begin(), e2.end()));
        if (out.is_open()) {
            const int64_t n = (int64_t) got.size();
            out.write((const char *) &n, 8);
            out.write((const char *) got.data(), n * 4);
            if (!out) throw std::runtime_error("cannot write " + save);
        }
        if (ref.is_open()) {
            int64_t n = 0;
            if (!ref.read((char *) &n, 8) || n != (int64_t) got.size()) throw std::runtime_error(rows + ": another picture's size at " + name);
            std::vector<float> x(n);
            if (!ref.read((char *) x.data(), n * 4)) throw std::runtime_error(rows + " ends early");
            double e = 0, r2 = 0, worst = 1;
            for (int64_t k = 0; k < n; k += E) {
                double d = 0, u = 0, v = 0;
                for (int j = 0; j < E; ++j) { const double g = x[k + j], h = got[k + j]; d += g * h; u += g * g; v += h * h; e += (g - h) * (g - h); }
                r2 += u;
                worst = std::min(worst, d / std::sqrt(u * v));
            }
            printf(", relative error %.5f, worst cosine %.6f", std::sqrt(e / r2), worst);
        }
        if (launches) printf(", g906 kernels: %lld attention, %lld products, %lld norms", (long long) (a1 - a0), (long long) (m1 - m0), (long long) (n1 - n0));
        printf("\n");
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-vision-bench: %s\n", e.what());
        return 1;
    }
}

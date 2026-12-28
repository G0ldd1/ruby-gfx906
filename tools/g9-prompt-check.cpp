// g9-prompt-check MODEL TEXT TOKENS OUT [REF] [--step]: read the first TOKENS tokens of TEXT as a server does (--step: one at a time,
// the reference), then score the next 128 of the text. OUT gets the logits; with REF (another run's OUT) the two are compared: the
// mean and largest KL divergence, the top choice, and how many greedy tokens agree from the prompt's end.
#include "cascade.h"
#include "config.h"
#include "nemochonk.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
using namespace g9;

int main(int argc, char ** argv) try {
    bool step = false;
    if (argc > 1 && !strcmp(argv[argc - 1], "--step")) { step = true; --argc; }
    if (argc != 5 && argc != 6) { fprintf(stderr, "usage: g9-prompt-check MODEL TEXT TOKENS OUT [REF] [--step]\n"); return 2; }
    constexpr int scored = 128;
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    Text text(argv[1]);
    std::ifstream in(argv[2]);
    std::string body((std::istreambuf_iterator<char>(in)), {});
    if (body.empty()) throw std::runtime_error("no text");
    const int n = std::stoi(argv[3]);
    auto ids = text.tokenize(body, true, false);
    while ((int) ids.size() < n + scored) ids.insert(ids.end(), ids.begin() + 1, ids.begin() + std::min<size_t>(ids.size(), n + scored + 1 - ids.size()));
    const int ctx = n + 2 * scored + 16;
    std::unique_ptr<Cascade> c;
    std::unique_ptr<NemoChonk> m;
    std::vector<float> row(text.n_vocab());
    int chunk;
    if (mc.arch == Arch::NEMOTRON) { c = std::make_unique<Cascade>(f, ctx); chunk = Cascade::chunk; }
    else if (mc.arch == Arch::NEMOCHONK) { m = std::make_unique<NemoChonk>(f, ctx); chunk = NemoChonk::chunk(); }
    else throw std::runtime_error("Cascade-3 or NemoChonk only");
    auto decode = [&](int id) { if (c) { c->decode(id); c->logits_to_host(row.data()); } else row = m->decode(id); };
    auto prompt = [&] {
        if (c) c->reset(); else m->reset();
        if (step) { for (int i = 0; i < n; ++i) decode(ids[i]); return; }
        for (int i = 0; i < n; i += chunk) {
            const int k = std::min(chunk, n - i);
            if (c) c->read(&ids[i], k, i + k == n); else { const auto & l = m->read(&ids[i], k, i + k == n); if (i + k == n) row = l; }
        }
        if (c) c->logits_to_host(row.data());
    };
    const size_t V = row.size();
    std::vector<float> all;
    const auto t0 = std::chrono::steady_clock::now();
    prompt();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> end = row;
    for (int i = 0; i < scored; ++i) {
        all.insert(all.end(), row.begin(), row.end());
        decode(ids[n + i]);
    }
    prompt();
    const bool again = row == end;   // the same prompt read twice gives the same bits
    std::vector<int32_t> greedy;
    for (int i = 0; i < scored; ++i) {
        greedy.push_back(std::max_element(row.begin(), row.end()) - row.begin());
        decode(greedy.back());
    }
    std::ofstream out(argv[4], std::ios::binary);
    out.write((const char *) greedy.data(), greedy.size() * 4);
    out.write((const char *) all.data(), all.size() * 4);
    printf("prompt %d tokens in %.2f s (%.0f tok/s, pieces of %d); read twice: %s\n", n, s, n / s, step ? 1 : chunk, again ? "same bits" : "DIFFERENT");
    if (argc == 6) {
        std::ifstream r(argv[5], std::ios::binary);
        std::vector<int32_t> g(scored);
        std::vector<float> b(all.size());
        r.read((char *) g.data(), g.size() * 4);
        r.read((char *) b.data(), b.size() * 4);
        if (!r) throw std::runtime_error("bad reference file");
        double sum = 0, worst = 0;
        int same = 0, agree = 0;
        for (int i = 0; i < scored; ++i) {
            const float * p = &b[i * V], * q = &all[i * V];
            const int tp = std::max_element(p, p + V) - p, tq = std::max_element(q, q + V) - q;
            double zp = 0, zq = 0, kl = 0;
            for (size_t j = 0; j < V; ++j) { zp += std::exp((double) p[j] - p[tp]); zq += std::exp((double) q[j] - q[tq]); }
            for (size_t j = 0; j < V; ++j) {
                const double lp = (double) p[j] - p[tp] - std::log(zp), lq = (double) q[j] - q[tq] - std::log(zq);
                kl += std::exp(lp) * (lp - lq);
            }
            sum += kl;
            worst = std::max(worst, kl);
            same += tp == tq;
        }
        while (agree < scored && greedy[agree] == g[agree]) ++agree;
        printf("against the reference: mean KLD %.2e, largest %.2e, same top %d/%d, greedy %d/%d\n", sum / scored, worst, same, scored, agree, scored);
    }
    return again ? 0 : 1;
} catch (const std::exception & e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}

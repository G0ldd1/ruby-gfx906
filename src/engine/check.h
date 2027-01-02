// g9-server MODEL.gguf --engine NAME --engine-check: does a plugged-in engine keep engine.h's rules? Every comparison is bit for bit
// on whole rows of logits. It says nothing about whether the engine's numbers are the model's: tests/engine_match.py does.
#pragma once
#include "engine.h"
#include "../core/pipe_groups.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace g9plug {

class Check {
public:
    explicit Check(Engine & e) : e_(e), i_(e.info()) {}

    // prints a line a check; the number that failed
    int run(bool native = false, int max_drafts = -1) {
        e_.begin_thread();
        one("sizes", [&] {
            need(i_.n_vocab > 0 && i_.n_embd > 0 && i_.slots > 0 && i_.chunk > 0 && i_.batch > 0 && i_.drafts >= 0 && i_.top >= 0, "a size in info() is not positive");
            need(i_.rows >= 1 + i_.drafts, "rows is less than 1 + drafts");
            need(i_.rows >= i_.batch, "rows is less than batch");
            need(i_.n_ctx >= 256, "a context under 256 tokens");
        });
        if (bad_) return bad_;
        const int n = std::max(40, std::min(2 * i_.chunk + i_.chunk / 3 + 5, i_.n_ctx / 2 - GEN));
        A_ = tokens(n, 1);
        one("reads and steps", [&] { ref_ = plain(0, A_); need(ref_.tok.size() == (size_t) GEN, "no tokens"); });
        if (bad_) return bad_;
        one("the same again", [&] { same(plain(0, A_), ref_, "a second run"); });
        one("top() is the logits' largest", [&] { top_rows(); });
        one("right drafts", [&] { drafts(false); });
        one("wrong drafts", [&] { drafts(true); });
        one("its own drafts", [&] { own_drafts(); });
        one("going back", [&] { back(); });
        one("a dropped step", [&] { dropped(); });
        one("save and load", [&] { saves(); });
        one("other slots", [&] { slots(); });
        one("a second chat joins", [&] { joins(); });
        one("a prompt after a step for two", [&] { prompt_next(); });
        one("two groups in flight", [&] { piped(); });
        if (native) one("native generation rollback", [&] { native_loop(max_drafts); });
        printf("%s: %d failed\n", bad_ ? "FAILED" : "PASSED", bad_);
        return bad_;
    }

private:
    static constexpr int GEN = 24;
    struct Reply { std::vector<int32_t> tok; std::vector<std::vector<float>> row; };   // row k: what tok[k] was picked from
    Engine & e_;
    const Info i_;
    std::vector<int32_t> A_;
    Reply ref_;
    std::string note_;
    int bad_ = 0;

    template<class F> void one(const char * name, F f) {
        note_.clear();
        std::string err;
        try { f(); } catch (const std::exception & x) { err = x.what(); }
        bad_ += !err.empty();
        printf("%s %s%s%s\n", err.empty() ? "ok  " : "FAIL", name, err.empty() && note_.empty() ? "" : ": ", (err.empty() ? note_ : err).c_str());
        fflush(stdout);
        if (!err.empty()) for (int s = 0; s < i_.slots; ++s) try { e_.go_back(s, 0); } catch (...) {}
    }
    static void need(bool ok, const std::string & what) { if (!ok) throw std::runtime_error(what); }

    std::vector<int32_t> tokens(int n, uint32_t seed) const {   // made-up prompt tokens, common ids
        std::vector<int32_t> v(n);
        uint32_t x = seed * 2654435761u + 1;
        for (int32_t & t : v) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; t = (int32_t) (std::min(300, i_.n_vocab / 4) + x % (uint32_t) std::max(1, std::min(8000, i_.n_vocab / 2))); }
        return v;
    }
    std::vector<float> row(int r) { std::vector<float> v(i_.n_vocab); e_.logits(r, v.data()); return v; }
    static int32_t best(const std::vector<float> & v) { return (int32_t) (std::max_element(v.begin(), v.end()) - v.begin()); }
    static bool equal(const std::vector<float> & a, const std::vector<float> & b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(float)); }
    void same(const Reply & a, const Reply & b, const std::string & what) const {
        for (size_t k = 0; k < std::min(a.row.size(), b.row.size()); ++k) if (!equal(a.row[k], b.row[k])) {
            double d = 0;
            for (size_t i = 0; i < a.row[k].size(); ++i) d = std::max(d, (double) std::fabs(a.row[k][i] - b.row[k][i]));
            char m[96]; snprintf(m, sizeof m, ": token %zu's logits differ by up to %.3g", k, d);
            throw std::runtime_error(what + m);
        }
        need(a.tok == b.tok, what + ": other tokens");
    }

    // T[from ..) in chunks, the last token on its own
    void feed(int s, const std::vector<int32_t> & T, int from) {
        const int N = (int) T.size();
        for (int a = from; a < N - 1;) { const int n = std::min(i_.chunk, N - 1 - a); e_.read(s, &T[a], n, false); a += n; }
        e_.read(s, &T[N - 1], 1, true);
    }
    void take(Reply & r, std::vector<float> v) { r.tok.push_back(best(v)); r.row.push_back(std::move(v)); }
    void go_on(int s, Reply & r) {
        while ((int) r.tok.size() < GEN) {
            const Run u{s, &r.tok.back(), 1};
            e_.step(&u, 1, 0);
            std::vector<float> v = row(0);
            e_.commit(s, 1);
            take(r, std::move(v));
        }
    }
    Reply plain(int s, const std::vector<int32_t> & T) {
        e_.go_back(s, 0);
        feed(s, T, 0);
        Reply r;
        take(r, row(0));
        go_on(s, r);
        return r;
    }

    // The engine's own loop against plain greedy steps: plain and drafted, ended at several lengths and cancelled. After an end
    // the state must hold exactly the kept tokens; after a cancelled reply the slot must start over cleanly.
    void native_loop(int max_drafts) {
        auto * native = dynamic_cast<NativeLoop *>(&e_);
        need(native != nullptr, "the engine has no NativeLoop interface");
        const int most = max_drafts < 0 ? i_.drafts : std::min(max_drafts, i_.drafts);
        struct Sink final : NativeSink {
            Sink(int n, bool leave) : limit(n), leave(leave) {}
            bool cancelled() const override { return leave && (int) ids.size() >= limit; }
            bool push(int32_t token) override {
                if (stopped) { overrun = true; return false; }
                if (cancelled()) { stopped = true; return false; }
                ids.push_back(token);
                stopped = !leave && (int) ids.size() == limit;
                return !stopped;
            }
            const int limit;
            const bool leave;
            std::vector<int32_t> ids;
            bool stopped = false, overrun = false;
        };
        int made = 0, kept = 0;
        const auto run = [&](int drafts, int n, bool leave, const std::string & at) {
            e_.go_back(0, 0);
            feed(0, A_, 0);
            Sink sink(n, leave);
            NativeResult result;
            const bool ran = native->generate_native({0, GEN, drafts}, sink, result);
            need(ran || leave, "the engine declined" + at);
            need(!sink.overrun, "the engine pushed after stop" + at);
            need((int) sink.ids.size() == n && std::equal(sink.ids.begin(), sink.ids.end(), ref_.tok.begin()), "other greedy tokens" + at);
            if (leave) return;
            need(result.committed == n - 1, "wrong committed count" + at);
            need(native_counts_ok(result, n - 1, drafts), "inconsistent counts" + at);
            made += result.proposed; kept += result.accepted;
            const Run next{0, &sink.ids.back(), 1};
            e_.step(&next, 1, 0);
            const auto logits = row(0);
            e_.commit(0, 1);
            need(equal(logits, ref_.row[n]), "next logits differ" + at);
        };
        for (int drafts : {0, most}) {
            const std::string with = ", at most " + std::to_string(drafts) + " drafts";
            for (int n : {1, 2, 3, 11, GEN - 1}) run(drafts, n, false, " after " + std::to_string(n) + " tokens" + with);
            for (int n : {0, 5}) {
                run(drafts, n, true, " when cancelled after " + std::to_string(n) + " tokens" + with);
                run(drafts, 11, false, " in the reply after a cancelled one" + with);
            }
            if (most == 0) break;
        }
        note_ = std::to_string(kept) + " of " + std::to_string(made) + " drafts right";
    }

    void top_rows() {
        if (i_.top == 0) { note_ = "none, whole rows only"; return; }
        e_.go_back(0, 0);
        feed(0, A_, 0);
        const std::vector<float> v = row(0);
        std::vector<int32_t> o(v.size());
        std::iota(o.begin(), o.end(), 0);
        for (int k : {1, std::min(20, i_.top), i_.top}) {
            if (k > i_.n_vocab) continue;
            std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int32_t a, int32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
            std::vector<int32_t> id(k); std::vector<float> x(k);
            e_.top(0, k, id.data(), x.data());
            for (int j = 0; j < k; ++j) need(id[j] == o[j] && x[j] == v[o[j]], "place " + std::to_string(j) + " of " + std::to_string(k));
        }
        if (auto * w = dynamic_cast<RowWeight *>(&e_)) {
            const int k = std::min(i_.top, i_.n_vocab);
            std::vector<int32_t> id(k), id2(k); std::vector<float> x(k), x2(k);
            e_.top(0, k, id.data(), x.data());
            const double got = w->top_weight(0, k, id2.data(), x2.data());
            need(id == id2 && x == x2, "top_weight() gives other tokens than top()");
            double sum = 0;
            for (float a : v) sum += std::exp((double) a - (double) x[0]);
            need(std::fabs(got / sum - 1) < 1e-5, "the row's weight is " + std::to_string(got) + ", not " + std::to_string(sum));
        }
        need(equal(row(0), v), "logits() after top() gives another row");
    }

    // steps of 1 + d tokens with the known reply as drafts; wrong: one of them changed, and only what is right is kept
    void drafts(bool wrong) {
        if (i_.rows < 2) { note_ = "one token a step"; return; }
        for (int d = 1; d < std::min(i_.rows, GEN); ++d) {
            e_.go_back(0, 0);
            feed(0, A_, 0);
            Reply r;
            take(r, row(0));
            for (int turn = 0; (int) r.tok.size() < GEN; ++turn) {
                const int at = (int) r.tok.size() - 1, n = std::min(d, GEN - 1 - at);
                std::vector<int32_t> t(ref_.tok.begin() + at, ref_.tok.begin() + at + 1 + n);
                const int spoil = wrong && n > 0 ? 1 + turn % n : n + 1;
                if (spoil <= n) t[spoil] = (t[spoil] + 1) % i_.n_vocab;
                const Run u{0, t.data(), 1 + n};
                e_.step(&u, 1, 0);
                const int keep = std::min(spoil, n + 1);   // the last good row is spoil - 1
                for (int k = 0; k < keep && (int) r.tok.size() < GEN; ++k) take(r, row(k));
                e_.commit(0, keep);
            }
            same(r, ref_, std::to_string(d) + (d == 1 ? " draft" : " drafts") + " a step");
        }
    }

    // a step that is never committed (an error, as the server meets it): short prompts after it read as on a fresh slot
    void dropped() {
        if (i_.rows < 2) { note_ = "one token a step"; return; }
        for (int n : {9, 10, 17, 18, 25, 33}) {
            const std::vector<int32_t> B = tokens(n, 77 + n);
            const Reply fresh = plain(0, B);
            for (int d : {1, std::min(i_.rows, GEN) - 1}) {
                e_.go_back(0, 0);
                feed(0, A_, 0);
                const Run u{0, ref_.tok.data(), 1 + d};
                e_.step(&u, 1, 0);
                same(plain(0, B), fresh, std::to_string(n) + " tokens after a dropped step of " + std::to_string(1 + d));
            }
        }
    }

    void own_drafts() {
        if (i_.drafts == 0) { note_ = "none"; return; }
        int steps = 0, made = 0, kept = 0;
        for (int d : {1, i_.drafts}) {
            e_.go_back(0, 0);
            feed(0, A_, 0);
            Reply r;
            take(r, row(0));
            while ((int) r.tok.size() < GEN) {
                std::vector<int32_t> t(1 + d);
                t[0] = r.tok.back();
                const int n = e_.draft(0, t[0], &t[1], d);
                need(n >= 0 && n <= d, "draft() gave " + std::to_string(n) + " of at most " + std::to_string(d));
                for (int k = 1; k <= n; ++k) need(t[k] >= 0 && t[k] < i_.n_vocab, "a draft outside the vocabulary");
                const Run u{0, t.data(), 1 + n};
                e_.step(&u, 1, 0);
                int j = 0;
                for (;; ++j) { take(r, row(j)); if (j >= n || r.tok.back() != t[1 + j]) break; }
                e_.commit(0, 1 + j);
                ++steps; made += n; kept += j;
            }
            r.tok.resize(GEN); r.row.resize(GEN);
            same(r, ref_, "up to " + std::to_string(d) + " a step");
        }
        note_ = std::to_string(kept) + " of " + std::to_string(made) + " right in " + std::to_string(steps) + " steps";
    }

    // after a reply, a prompt that shares n tokens: what is read from where the state goes back to must be a fresh read
    void back() {
        const int N = (int) A_.size();
        int kept = 0;
        for (int n : {0, 1, N / 7, N / 2, N / 2 + 1, i_.chunk, i_.chunk + 1, N - 2}) {
            if (n < 0 || n > N - 2) continue;
            plain(0, A_);
            const int b = e_.can_go_back(0, n);
            need(b >= 0 && b <= n, "can_go_back(" + std::to_string(n) + ") = " + std::to_string(b));
            std::vector<int32_t> B = tokens(N, 2);
            std::copy(A_.begin(), A_.begin() + n, B.begin());
            e_.go_back(0, b);
            Reply r, f;
            feed(0, B, b);
            take(r, row(0));
            go_on(0, r);
            f = plain(0, B);
            same(r, f, "back from " + std::to_string(n) + " shared tokens to " + std::to_string(b));
            kept += b > 0;
        }
        plain(0, A_);   // the same prompt again
        const int b = e_.can_go_back(0, N - 1);
        if (b == N - 1) {
            e_.go_back(0, b);
            Reply r;
            feed(0, A_, b);
            take(r, row(0));
            go_on(0, r);
            same(r, ref_, "the same prompt again");
        }
        if (b < N - 1 && !i_.saves) note_ = "the same prompt again reads " + std::to_string(N - b) + " of its " + std::to_string(N) + " tokens";
        else if (!kept) note_ = "only to where a prompt ended";
    }

    void saves() {
        if (!i_.saves) { note_ = "none"; return; }
        const int N = (int) A_.size();
        e_.go_back(0, 0);
        for (int a = 0; a < N - 1;) { const int n = std::min(i_.chunk, N - 1 - a); e_.read(0, &A_[a], n, false); a += n; }
        std::vector<uint8_t> b(e_.save_bytes(0));
        need(!b.empty(), "save_bytes() is 0");
        e_.save(0, b.data());
        for (int k = 0; k < 2; ++k) {   // twice: loading must not use the bytes up
            e_.read(0, &A_[N - 1], 1, true);
            Reply r;
            take(r, row(0));
            go_on(0, r);
            same(r, ref_, k ? "after load()" : "after save()");
            const std::vector<int32_t> more = tokens(std::min(i_.chunk, 60), 3);
            e_.read(0, more.data(), (int) more.size(), false);
            e_.load(0, b.data(), b.size(), N - 1);
        }
        e_.read(0, &A_[N - 1], 1, true);
        Reply r;
        take(r, row(0));
        go_on(0, r);
        same(r, ref_, "after a second load()");
        note_ = std::to_string(b.size() / 1048576.0).substr(0, 6) + " MB for " + std::to_string(N - 1) + " tokens";
    }

    // two chats read and written in turns, then together in one step, each as when it is alone
    void slots() {
        if (i_.slots < 2) { note_ = "one"; return; }
        const int z = i_.slots - 1;
        const std::vector<int32_t> B = tokens((int) A_.size() / 2 + 3, 4);
        const Reply rb = plain(z, B);
        same(plain(z, A_), ref_, "slot " + std::to_string(z));
        for (bool together : {false, true}) {
            if (together && i_.batch < 2) continue;
            e_.go_back(0, 0); e_.go_back(z, 0);
            const int Na = (int) A_.size(), Nb = (int) B.size();
            for (int a = 0, b = 0; a < Na - 1 || b < Nb - 1;) {
                if (a < Na - 1) { const int n = std::min(i_.chunk, Na - 1 - a); e_.read(0, &A_[a], n, false); a += n; }
                if (b < Nb - 1) { const int n = std::min(i_.chunk, Nb - 1 - b); e_.read(z, &B[b], n, false); b += n; }
            }
            Reply x, y;
            e_.read(0, &A_[Na - 1], 1, true); take(x, row(0));
            e_.read(z, &B[Nb - 1], 1, true); take(y, row(0));
            while ((int) x.tok.size() < GEN) {
                const Run u[2] = {{z, &y.tok.back(), 1}, {0, &x.tok.back(), 1}};
                std::vector<float> vy, vx;
                if (together) { e_.step(u, 2, 0); vy = row(0); vx = row(1); e_.commit(0, 1); e_.commit(z, 1); }
                else { e_.step(u, 1, 0); vy = row(0); e_.commit(z, 1); e_.step(u + 1, 1, 0); vx = row(0); e_.commit(0, 1); }
                take(y, std::move(vy)); take(x, std::move(vx));
            }
            same(x, ref_, together ? "the first of two in one step" : "the first of two in turns");
            same(y, rb, together ? "the second of two in one step" : "the second of two in turns");
        }
        note_ = std::to_string(i_.slots) + (i_.batch > 1 ? ", " + std::to_string(i_.batch) + " a step" : ", in turns");
    }

    // two chats draft and write in one step, and the next call is a new prompt: what the drafts prepared for a step alone is left over
    void prompt_next() {
        if (i_.slots < 2 || i_.batch < 2 || i_.drafts == 0 || i_.rows < 4) { note_ = "no drafts for two"; return; }
        const int z = i_.slots - 1;
        const std::vector<int32_t> B = tokens((int) A_.size() / 2 + 3, 4);
        const Reply rb = plain(z, B);
        auto * w = dynamic_cast<Writers *>(&e_);
        e_.go_back(0, 0); e_.go_back(z, 0);
        feed(0, A_, 0); feed(z, B, 0);
        if (w) w->writers(2);
        int32_t a[2] = {ref_.tok[0], 0}, b[2] = {rb.tok[0], 0};
        const int na = std::min(1, e_.draft(0, a[0], &a[1], 1)), nb = std::min(1, e_.draft(z, b[0], &b[1], 1));
        const Run u[2] = {{0, a, 1 + na}, {z, b, 1 + nb}};
        e_.step(u, 2, 0);
        e_.commit(0, 1); e_.commit(z, 1);
        if (w) w->writers(1);
        const std::vector<int32_t> more = tokens(20, 6);
        e_.read(z, more.data(), (int) more.size(), true);   // the chat goes on with a new turn
        const std::vector<float> got = row(0);
        e_.go_back(z, 0);
        feed(z, B, 0);
        const Run one_{z, b, 1};
        e_.step(&one_, 1, 0); (void) row(0); e_.commit(z, 1);
        e_.read(z, more.data(), (int) more.size(), true);
        need(equal(got, row(0)), "the new prompt's logits are not the ones it has alone");
        note_ = std::to_string(na + nb) + " drafts";
    }

    // Pipeline: two groups of chats in flight, with right and wrong guesses in every width, each chat as when it is alone
    void piped() {
        auto * p = dynamic_cast<Pipeline *>(&e_);
        const int rows = p ? p->pipe_rows() : 0, lanes = rows ? p->pipe_lanes() : 0;
        if (rows < 2 || i_.slots < 2) { note_ = "none"; return; }
        auto * w = dynamic_cast<Writers *>(&e_);
        int shapes = 0, own = 0;
        for (int n = 1; n <= std::min(lanes, i_.slots / 2); ++n) {
            std::vector<Reply> f;
            std::vector<std::vector<int32_t>> T;
            for (int s = 0; s < 2 * n; ++s) {
                T.push_back(s ? tokens((int) A_.size() / 2 + 3 + 5 * s, 40 + s) : A_);
                f.push_back(s ? plain(s, T[s]) : ref_);
            }
            // d guesses a chat; 0: the engine's own ones
            for (int d = 0; d <= rows / n - 1; ++d) {
                std::vector<Reply> r(2 * n);
                std::vector<std::vector<int32_t>> t(2 * n);
                std::vector<int> keep(2 * n);
                for (int s = 0; s < 2 * n; ++s) { e_.go_back(s, 0); feed(s, T[s], 0); take(r[s], row(0)); }
                int turn[2] = {};
                std::vector<Run> u[2];
                g9::pipe_groups(
                    [&](int g) {
                        for (int s = g * n; s < (g + 1) * n; ++s) if ((int) r[s].tok.size() >= GEN) return false;
                        if (w) w->writers(n);
                        u[g].clear();
                        for (int s = g * n; s < (g + 1) * n; ++s) {
                            const int at = (int) r[s].tok.size() - 1;
                            t[s].assign(1, f[s].tok[at]);
                            if (d == 0) { t[s].resize(rows / n); const int k = e_.draft(s, t[s][0], &t[s][1], rows / n - 1); t[s].resize(1 + k); own += k; }
                            else {
                                (void) e_.draft(s, t[s][0], &(t[s].resize(1 + d), t[s])[1], d);   // as the server does
                                // chats of a group may have guesses of other lengths
                                const int k = std::min(std::max(0, d - (s - g * n + turn[g]) % 2), GEN - 1 - at);
                                t[s].assign(f[s].tok.begin() + at, f[s].tok.begin() + at + 1 + k);
                                if (k > 0 && turn[g] % 2) { const int b = 1 + (turn[g] + s) % k; t[s][b] = (t[s][b] + 1) % i_.n_vocab; }
                            }
                            u[g].push_back({s, t[s].data(), (int) t[s].size()});
                        }
                        ++turn[g];
                        return true;
                    },
                    [&](int g) { p->far(g, u[g].data(), (int) u[g].size()); },
                    [&](int g) { p->home(g, 0); },
                    [&](int g) {
                        int a = 0;
                        for (int s = g * n; s < (g + 1) * n; ++s) {
                            const int k = (int) t[s].size(), at = (int) r[s].tok.size();
                            int j = 0;
                            for (;; ++j) { if (at + j < GEN) take(r[s], row(a + j)); if (j + 1 >= k || at + j >= GEN || t[s][j + 1] != f[s].tok[at + j]) break; }
                            keep[s] = 1 + j;
                            a += k;
                        }
                        for (int s = g * n; s < (g + 1) * n; ++s) e_.commit(s, keep[s]);
                    });
                if (w) w->writers(1);
                for (int s = 0; s < 2 * n; ++s) {
                    Reply x = f[s];
                    x.tok.resize(r[s].tok.size()); x.row.resize(r[s].row.size());
                    same(r[s], x, "chat " + std::to_string(s) + " of " + std::to_string(2 * n) + ", " + (d ? std::to_string(d) : std::string("its own")) + " guesses");
                }
                ++shapes;
            }
        }
        same(plain(0, A_), ref_, "a chat alone after it");
        note_ = std::to_string(shapes) + " shapes, " + std::to_string(own) + " guesses of its own";
    }

    // one chat writes alone with right drafts, then a second one joins it, with a draft each: after an odd and an even number of steps alone
    void joins() {
        if (i_.slots < 2 || i_.batch < 2 || i_.drafts == 0 || i_.rows < 4) { note_ = "no drafts for two"; return; }
        const int z = i_.slots - 1, wide = std::min(i_.rows, 5);
        const std::vector<int32_t> B = tokens((int) A_.size() / 2 + 3, 4);
        const Reply rb = plain(z, B);
        auto * w = dynamic_cast<Writers *>(&e_);
        int drafted = 0;
        // both: the second chat is read before the first one's steps alone, which then ask for their best token only, as the server does
        for (const auto & [alone, both] : {std::pair{0, false}, {1, false}, {2, false}, {3, false}, {1, true}, {2, true}}) {
            e_.go_back(0, 0); e_.go_back(z, 0);
            if (w) w->writers(1);
            Reply x, y;
            feed(0, A_, 0); take(x, row(0));
            if (both) { feed(z, B, 0); take(y, row(0)); }
            for (int k = 0; k < alone; ++k) {
                const int at = (int) x.tok.size() - 1;
                const Run u{0, &ref_.tok[at], wide};
                e_.step(&u, 1, both ? 1 : 0);
                for (int j = 0; j < wide; ++j) {
                    if (!both) { take(x, row(j)); continue; }
                    int32_t id; float v;   // no row(): reading every score would end the short step this is about
                    e_.top(j, 1, &id, &v);
                    x.tok.push_back(id); x.row.push_back(ref_.row[at + 1 + j]);
                }
                e_.commit(0, wide);
            }
            if (!both) { feed(z, B, 0); take(y, row(0)); }
            if (w) w->writers(2);
            for (int turn = 0; (int) std::max(x.tok.size(), y.tok.size()) < GEN - 2; ++turn) {
                Reply * r[2] = {&x, &y};
                const Reply * f[2] = {&ref_, &rb};
                const int sl[2] = {0, z};
                int32_t t[2][2];
                Run u[2];
                int n[2], keep[2];
                for (int i = 0; i < 2; ++i) {
                    const int at = (int) r[i]->tok.size() - 1;
                    t[i][0] = f[i]->tok[at];
                    n[i] = std::min(1, e_.draft(sl[i], t[i][0], &t[i][1], 1));
                    t[i][1] = f[i]->tok[at + 1];   // right, but for every third
                    const bool wrong = n[i] && (turn + i) % 3 == 2;
                    if (wrong) t[i][1] = (t[i][1] + 1) % i_.n_vocab;
                    keep[i] = wrong ? 1 : 1 + n[i];
                    u[i] = {sl[i], t[i], 1 + n[i]};
                    drafted += n[i];
                }
                e_.step(u, 2, 0);
                for (int i = 0, a = 0; i < 2; a += 1 + n[i], ++i) for (int k = 0; k < keep[i]; ++k) take(*r[i], row(a + k));
                for (int i = 0; i < 2; ++i) e_.commit(sl[i], keep[i]);
            }
            if (w) w->writers(1);
            const std::string at = " after " + std::to_string(alone) + (both ? " short steps alone" : " steps alone");
            x.tok.resize(std::min<size_t>(x.tok.size(), GEN)); y.tok.resize(std::min<size_t>(y.tok.size(), GEN));
            for (int i = 0; i < 2; ++i) {
                const Reply & r = i ? y : x, & f = i ? rb : ref_;
                for (size_t k = 0; k < r.tok.size(); ++k) need(r.tok[k] == f.tok[k], std::string(i ? "the second" : "the first") + " chat: token " + std::to_string(k) + " is another one" + at);
            }
            Reply xc = x, fc = ref_;
            xc.row.resize(x.tok.size()); fc.row.resize(x.tok.size()); fc.tok.resize(x.tok.size());
            same(xc, fc, "the first chat" + at);
        }
        note_ = std::to_string(drafted) + " drafts";
    }
};

} // namespace g9plug

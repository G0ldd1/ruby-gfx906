// Long lookups that follow a copy (G9_LOOKUP_TRAIL). Host only, no model:
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -Isrc/core tests/lookup-copy.cpp -o lookup-copy && ./lookup-copy FILE...
// 1. LookupIndex finds what the scan of 2.2.2 finds: same length, same drafts, at every place of every text
// 2. LookupTrail: a copy with changes is never drafted from an image row, never past the room given, and takes fewer checks
// 3. lookup_lines: what cat -n, Read, grep -n, grep -rn -C and a diff show, without what stands in front of the lines
// FILE...: source files; a word or a mark is a token here
#include "spec_ctl.h"
#include "lookup_lines.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>

using namespace g9;
using V = std::vector<int32_t>;
static int fails = 0;
static void ok(bool c, const std::string & what) { printf("%s  %s\n", c ? "ok  " : "FAIL", what.c_str()); fails += !c; }

static V words(const std::string & s) {
    static std::map<std::string, int32_t> id;
    V v;
    for (size_t i = 0; i < s.size();) {
        size_t e = i + 1;
        if (isalnum((unsigned char) s[i]) || s[i] == '_') while (e < s.size() && (isalnum((unsigned char) s[e]) || s[e] == '_')) ++e;
        else if (s[i] == ' ') while (e < s.size() && s[e] == ' ') ++e;
        v.push_back(id.emplace(s.substr(i, e - i), (int32_t) id.size() + 10).first->second);
        i = e;
    }
    return v;
}
static V strip(const std::string & s, int level) {
    V alt;
    for (auto & x : lookup_lines(s, level)) { const V v = words(x); if (!alt.empty()) alt.push_back(-1); alt.insert(alt.end(), v.begin(), v.end()); }
    return alt;
}

struct Same { long asked = 0, found = 0, bad = 0; };
// every place of t from `from` on: the scan against the index, in the text itself and in alt
static void same(const V & t, const V & alt, size_t from, Same & r, int nmax = 7) {
    LookupIndex ix, ia;
    ia.extend(alt);
    for (size_t n = std::max<size_t>(from, 2); n <= t.size(); ++n) {
        const auto h = [&](int i) { return t[i]; };
        ix.extend(V(t.begin(), t.begin() + n - 1));
        int32_t a[8], b[8]; int ca = 0, cb = 0, at = 0;
        const auto cmp = [&](int la, int lb) {
            ++r.asked; r.found += la > 0;
            if (la != lb || (la > 0 && (ca != cb || !std::equal(a, a + ca, b)))) ++r.bad;
        };
        const int l1 = LookupCtl::find(h, (int) n, a, nmax, ca);
        cmp(l1, LookupCtl::find_ix(ix, true, h, (int) n, b, nmax, cb, at));
        if (alt.empty()) continue;
        const int l2 = LookupCtl::find_in(alt, h, (int) n, a, nmax, ca);
        cmp(l2, LookupCtl::find_ix(ia, false, h, (int) n, b, nmax, cb, at));
    }
}

// Write `reply` after `prompt` as g9-server does, every draft checked against the reply. The checks (passes) it takes
struct Run { long passes = 0, drafts = 0, kept = 0, neg = 0, wide = 0; };
static Run write(const V & prompt, const V & alt, const V & reply, bool trail, int nmax = 7) {
    Run r;
    V all = prompt; all.insert(all.end(), reply.begin(), reply.end());
    LookupIndex ix, ia; ia.extend(alt);
    LookupTrail tr;
    for (size_t n = prompt.size() + 1; n < all.size();) {   // all[n - 1] is the pending token
        const auto h = [&](int i) { return all[i]; };
        int32_t d[8] = {-7, -7, -7, -7, -7, -7, -7, -7}; int c = 0;
        if (trail) { ix.extend(V(all.begin(), all.begin() + n - 1)); tr.offer(ix, ia, h, (int) n, d, nmax, c); }
        else {
            const int l = LookupCtl::find(h, (int) n, d, nmax, c);
            int32_t e[8]; int ce = 0;
            if (LookupCtl::find_in(alt, h, (int) n, e, nmax, ce) > l) { std::copy(e, e + ce, d); c = ce; }
            else if (!l) c = 0;
        }
        r.wide += c > nmax || (nmax < 8 && d[nmax] != -7);
        int k = 0;
        for (int i = 0; i < c; ++i) r.neg += d[i] < 0;
        while (k < c && n + k < all.size() && all[n + k] == d[k]) ++k;
        ++r.passes; r.drafts += c; r.kept += k;
        n += k + 1;
    }
    return r;
}

static std::string numbered(const std::string & s, const char * f, const std::string & path = "") {
    std::stringstream in(s); std::string l, o; int n = 1; char b[64];
    while (std::getline(in, l)) { snprintf(b, sizeof b, f, n++); o += path + b + l + "\n"; }
    return o;
}
static std::string swap(std::string s, const std::string & a, const std::string & b) {
    for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
    return s;
}

int main(int argc, char ** argv) {
    ok(lookup_trail_on(), "G9_LOOKUP_TRAIL is on by default");
    std::mt19937 rnd(7);
    {   // few different tokens, so matches of every length, ties, ends of stretches and image rows all happen
        Same r;
        for (int k = 0; k < 300; ++k) {
            const int kinds = 2 + (int) (rnd() % 6);
            V t, alt;
            for (int i = 0; i < 160; ++i) t.push_back(rnd() % 40 == 0 ? -2 - (int) (rnd() % 3) * 1000 : 1 + (int) (rnd() % kinds));
            while (alt.size() < 120) {   // pieces of the text
                const size_t a = rnd() % 140, n = 4 + rnd() % 20;
                if (!alt.empty()) alt.push_back(-1);
                for (size_t i = a; i < std::min(a + n, t.size()); ++i) if (t[i] >= 0) alt.push_back(t[i]);
            }
            same(t, alt, 2, r, 1 + (int) (rnd() % 7));
        }
        char b[160]; snprintf(b, sizeof b, "random texts: %ld lookups, %ld with a match, %ld differ from the scan", r.asked, r.found, r.bad);
        ok(r.bad == 0 && r.found > r.asked / 10, b);
    }
    {   // tokens taken back and put in, as a chat's next turn does
        long bad = 0;
        V t;
        LookupIndex ix;
        for (int k = 0; k < 400; ++k) {
            t.resize(rnd() % (t.size() + 1));
            for (int i = 0, n = rnd() % 60; i < n; ++i) t.push_back(1 + rnd() % 4);
            ix.sync(t);
            LookupIndex f; f.extend(t);
            bad += ix.tok != f.tok || ix.prev != f.prev || ix.key != f.key || (!t.empty() && ix.head != f.head);
        }
        ok(bad == 0, "an index kept through 400 rewinds is the one made anew");
    }
    for (int f = 1; f < argc; ++f) {
        std::ifstream in(argv[f]); std::stringstream ss; ss << in.rdbuf();
        std::string src = swap(ss.str(), "\r", "").substr(0, 24000);
        src.resize(src.rfind('\n') + 1);
        const std::string name = std::string(argv[f]).substr(std::string(argv[f]).rfind('/') + 1);
        // the reply: the file with one name changed everywhere, a line put in and a line taken out every so often
        std::map<std::string, int> cnt; { std::stringstream w(src); std::string x; while (w >> x) if (x.size() > 4 && std::all_of(x.begin(), x.end(), [](char c) { return isalnum((unsigned char) c) || c == '_'; })) ++cnt[x]; }
        std::string top; for (auto & c : cnt) if (top.empty() || c.second > cnt[top]) top = c.first;
        std::string ed; { std::stringstream l(top.empty() ? src : swap(src, top, "renamed_" + top)); std::string x; int n = 0; while (std::getline(l, x)) { if (++n % 41 == 0) ed += "    // a new line " + std::to_string(n) + "\n"; if (n % 67) ed += x + "\n"; } }
        const V reply = words(ed);
        std::string diff = "--- a/" + name + "\n+++ b/" + name + "\n@@ -1,9 +1,9 @@\n"; { std::stringstream l(src); std::string x; while (std::getline(l, x)) diff += " " + x + "\n"; }
        const std::pair<const char *, std::string> shown[] = {{"plain", src}, {"Read", numbered(src, "%6d\xe2\x86\x92")}, {"cat -n", numbered(src, "%6d\t")},
            {"grep -n", numbered(src, "%d:")}, {"grep -rn", numbered(src, "%d:", "src/a-2-b/" + name + ":")}, {"diff", diff}};
        for (auto & [how, text] : shown) {
            const V prompt = words("Here is the file:\n" + text + "\nRename it.\n"), a1 = strip(text, 1), a2 = strip(text, 2);
            V img = prompt; for (int i = 0; i < 40; ++i) img.insert(img.begin() + img.size() / 2, -1 - 1000 * (i + 1));
            const Run o = write(prompt, a1, reply, false), t = write(img, a2, reply, true);
            char b[240]; snprintf(b, sizeof b, "%s, %s: %zu tokens in %ld checks (2.2.2: %ld), drafts kept %.0f %% (%.0f %%)", name.c_str(), how, reply.size(), t.passes, o.passes,
                100.0 * t.kept / std::max(1l, t.drafts), 100.0 * o.kept / std::max(1l, o.drafts));
            ok(t.passes < o.passes && !t.neg && !t.wide, b);
            Same r; V all = img; all.insert(all.end(), reply.begin(), reply.begin() + std::min<size_t>(reply.size(), 1500));
            same(all, a2, img.size(), r);
            if (r.bad || !r.found) ok(false, std::string("  index against scan: ") + std::to_string(r.bad) + " differ of " + std::to_string(r.asked));
        }
    }
    {   // the stretches found
        using L = std::vector<std::string>;
        const std::string a = "\xe2\x86\x92";
        const auto is = [&](const char * what, const std::string & s, int level, const L & want) {
            const L got = lookup_lines(s, level);
            ok(got == want, std::string("lines: ") + what);
            if (got != want) for (auto & x : got) printf("        got [%s]\n", x.c_str());
        };
        is("Read", "     1" + a + "int a;\n     2" + a + "\n     3" + a + "int b;\nend", 1, {"int a;\n\nint b;"});
        is("cat -n", "     8\tx\n     9\ty\n    10\tz\n", 2, {"x\ny\nz"});
        is("two numbered lines are not a run", "     8\tx\n     9\ty\n", 2, {});
        is("grep -n", "12:foo(1)\n13:foo(2)\n20:foo(3)\n", 2, {"foo(1)\nfoo(2)", "foo(3)"});
        is("grep -n is left alone at level 1", "12:foo(1)\n13:foo(2)\n20:foo(3)\n", 1, {});
        is("grep -rn -C1", "a/b-2-c.py-4-one\na/b-2-c.py:5:two\na/b-2-c.py-6-three\n--\nz.py:9:four\n", 2, {"one\ntwo\nthree", "four"});
        is("diff", "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n one\n-old\n+new\n two\n", 2, {"one\nnew\ntwo", "one\nold\ntwo"});
        is("an image between two reads", "     1\ta\n     2\tb\n     3\tc\n\n     4\td\n     5\te\n     6\tf\n", 2, {"a\nb\nc", "d\ne\nf"});
        is("times are not grep", "it is 12:30 now\nor 9:15\nthen 10:00\n", 2, {});
        is("off", "12:foo(1)\n13:foo(2)\n20:foo(3)\n", 0, {});
    }
    if (argc > 1) {   // what it costs on a long prompt, on this machine's CPU (a figure, not a check)
        std::ifstream in(argv[1]); std::stringstream ss; ss << in.rdbuf();
        std::string s; while (s.size() < 800000) s += ss.str();
        const V t = words(s);
        const auto ms = [](auto f) { const auto a = std::chrono::steady_clock::now(); f(); return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
        LookupIndex ix; int32_t d[8]; int c, at;
        const auto h = [&](int i) { return i < (int) t.size() ? t[i] : 9; };
        const double l1 = ms([&] { lookup_lines(s, 1); }), l2 = ms([&] { lookup_lines(s, 2); }), mk = ms([&] { ix.extend(t); });
        const double sc = ms([&] { for (int k = 0; k < 20; ++k) LookupCtl::find(h, (int) t.size() + 1, d, 7, c); }) / 20;
        const double id = ms([&] { for (int k = 0; k < 20; ++k) LookupCtl::find_ix(ix, true, h, (int) t.size() + 1, d, 7, c, at); }) / 20;
        printf("cost  %zu KB, %zu tokens: lines level 1 %.1f ms, level 2 %.1f ms a request; index built in %.1f ms; a lookup with no match: scan %.0f us, index %.2f us\n",
            s.size() / 1000, t.size(), l1, l2, mk, sc * 1000, id * 1000);
    }
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

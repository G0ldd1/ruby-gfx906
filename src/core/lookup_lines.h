#pragma once
// The lines of a prompt that a tool showed with something in front of them, without it: the text half of g9-server's
// lookup_strip (G9_LOOKUP_STRIP). Host only, no tokenizer: tests/lookup-copy.cpp runs it.
// Claude Code's Read tool (and cat -n) number every line of a file it shows ("     1→import json", "     1\timport json"),
// and a reply that writes the file out again (Write, Edit, a code block) leaves the numbers out: the long lookups
// (LookupCtl) then never match more than one line of the prompt, and every line's end and start is a broken draft. The
// numbered runs of the prompt (3 or more lines numbered n, n + 1, ...) without their numbers, tokenized on their own and
// put end to end with -1 between them, are a second place for those lookups (G9_LOOKUP_STRIP, default on; 0: off). It only
// picks drafts: the replies are the same.
// The same for (G9_LOOKUP_STRIP=1: not these) grep -n's "12:text" / "12-text" and "path:12:text" / "path-12-text" (3 or more
// such lines, the numbers rising within a file; lines next to each other in the file stay together) and a unified diff's
// hunks, once as the new file has them and once as the old one had.
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace g9 {

inline constexpr const char * lookup_arrow = "\xe2\x86\x92";   // U+2192

// s: the prompt's text, a line break for an image. level 1: numbered lines, 2: grep -n's and diffs too. The stretches found
inline std::vector<std::string> lookup_lines(const std::string & s, int level) {
    std::vector<std::string> found;
    if (level <= 0 || (level < 2 && s.find(lookup_arrow) == std::string::npos && s.find('\t') == std::string::npos)) return found;
    auto put = [&](const std::string & seg) { if (!seg.empty()) found.push_back(seg); };
    std::string seg;
    int nl = 0;
    long prev = -2;
    auto flush = [&] {
        if (nl >= 3) put(seg);
        seg.clear(); nl = 0; prev = -2;
    };
    std::vector<std::string> gs;   // grep: the stretches of lines that follow each other
    std::string gp;                // the file of the last line
    int gl = 0;
    long gn = -2;
    auto gflush = [&] {
        if (gl >= 3) for (auto & x : gs) put(x);
        gs.clear(); gp.clear(); gl = 0; gn = -2;
    };
    std::string dn, dold;             // a diff hunk: the new file's lines, the old one's
    int dl = 0;
    bool hunk = false, del = false;
    auto dflush = [&] {
        if (dl >= 3) { put(dn); if (del) put(dold); }
        dn.clear(); dold.clear(); dl = 0; hunk = del = false;
    };
    const auto digit = [&](size_t i) { return s[i] >= '0' && s[i] <= '9'; };
    // "12:" / "12-" at i, or "path:12:" / "path-12-": the number, the text's start, the path
    const auto grep = [&](size_t i, size_t e, std::string & path, size_t & body) -> long {
        const auto num = [&](size_t k, char sep) -> long {
            size_t d = k;
            while (d < e && d - k < 8 && digit(d)) ++d;
            if (d == k || d >= e || (sep ? s[d] != sep : s[d] != ':' && s[d] != '-')) return -1;
            body = d + 1;
            return atol(s.c_str() + k);
        };
        path.clear();
        if (i >= e) return -1;
        if (digit(i)) if (const long v = num(i, 0); v >= 0) return v;
        if (!gp.empty() && e - i > gp.size() + 2 && s.compare(i, gp.size(), gp) == 0) {
            const char c = s[i + gp.size()];
            if (c == ':' || c == '-') if (const long v = num(i + gp.size() + 1, c); v >= 0) { path = gp; return v; }
        }
        for (const char c : {':', '-'}) {   // a name may hold "-2-" itself: the form with colons first
            size_t name = i; bool dot = false, slash = false;
            for (size_t k = i; k + 2 < e && k - i < 512 && s[k] != ' ' && s[k] != '\t'; ++k) {
                if (s[k] == '/') { slash = true; dot = false; name = k + 1; }
                if (s[k] == '.' && k > name) dot = true;
                if ((c == ':' ? dot || slash : dot) && k > i && s[k] == c && digit(k + 1))
                    if (const long v = num(k + 1, c); v >= 0) { path = s.substr(i, k - i); return v; }
            }
        }
        return -1;
    };
    for (size_t i = 0; i < s.size();) {
        size_t e = s.find('\n', i);
        if (e == std::string::npos) e = s.size();
        size_t k = i, d;
        while (k < e && s[k] == ' ') ++k;
        for (d = k; d < e && s[d] >= '0' && s[d] <= '9'; ++d) {}
        long num = -1;
        size_t body = 0;
        if (d > k && d - k <= 9) {
            if (e - d >= 3 && s.compare(d, 3, lookup_arrow) == 0) body = d + 3;
            else if (d < e && s[d] == '\t' && d - i >= 6) body = d + 1;   // cat -n: "%6d\t"
            if (body) num = atol(s.c_str() + k);
        }
        if (num >= 0 && nl > 0 && num == prev + 1) { seg += '\n'; seg.append(s, body, e - body); ++nl; prev = num; }
        else {
            flush();
            if (num >= 0) { seg.append(s, body, e - body); nl = 1; prev = num; }
        }
        if (level >= 2) {
            const char c = i < e ? s[i] : ' ';
            if (num < 0 && e - i >= 4 && s.compare(i, 4, "@@ -") == 0) { dflush(); hunk = true; }
            else if (hunk) {
                const bool head = c == '-' && e - i >= 4 && s.compare(i, 4, "--- ") == 0 && s.compare(e, 5, "\n+++ ") == 0;   // the next file
                if (num < 0 && !head && (c == ' ' || c == '+' || c == '-')) {
                    const size_t b = std::min(i + 1, e);
                    if (c != '-') { if (!dn.empty()) dn += '\n'; dn.append(s, b, e - b); }
                    if (c != '+') { if (!dold.empty()) dold += '\n'; dold.append(s, b, e - b); }
                    del |= c == '-'; ++dl;
                } else if (c != '\\') dflush();
            }
            if (!hunk) {
                std::string path;
                const long g = num >= 0 ? -1 : grep(i, e, path, body);
                if (g >= 0 && (gl == 0 || path != gp || g > gn)) {
                    if (gl > 0 && path == gp && g == gn + 1) gs.back() += '\n'; else gs.emplace_back();
                    gs.back().append(s, body, e - body);
                    gp = path; gn = g; ++gl;
                } else if (g >= 0) { gflush(); gs.emplace_back(s, body, e - body); gp = path; gn = g; gl = 1; }
                else if (!(gl > 0 && e - i == 2 && s.compare(i, 2, "--") == 0)) gflush();
            }
        }
        i = e + 1;
    }
    flush(); gflush(); dflush();
    return found;
}

} // namespace g9

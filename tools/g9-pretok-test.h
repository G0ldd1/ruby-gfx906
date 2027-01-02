// The splitters of third_party/llama.cpp/src/unicode.cpp that replace std::regex for the GPT-4o, Tekken and Flint patterns:
// the same words as std::regex on short text, and no crash on a long run of one character (std::regex ended the process at 40,000).
#pragma once
#include "../third_party/llama.cpp/src/unicode.h"
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace pretok {
#define G9_WORD_CASE(C) \
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+" C "|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*" C
#define G9_CONTR "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
#define G9_REST "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
// name, patterns as in llama-vocab.cpp (tests/audit224_test.py checks that they still are)
inline const std::vector<std::pair<const char *, std::vector<std::string>>> & kinds() {
    static const std::vector<std::pair<const char *, std::vector<std::string>>> k = {
        {"gpt-4o", {G9_WORD_CASE(G9_CONTR) "|\\p{N}{1,3}" G9_REST}},
        {"tekken", {G9_WORD_CASE("") "|\\p{N}" G9_REST}},
        {"tekken-num3", {G9_WORD_CASE("") "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}" G9_REST}},
        {"flint", {"\\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+",
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+" G9_CONTR
            "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*" G9_CONTR
            "| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
    };
    return k;
}

// the first text a splitter cuts differently from std::regex, or none
inline bool same(const char * name, const std::vector<std::string> & rx, const std::string & text) {
    std::vector<std::string> plain;
    for (const auto & r : rx) plain.push_back("(?:" + r + ")");   // not a pattern with a splitter: std::regex
    const auto a = unicode_regex_split(text, rx, false), b = unicode_regex_split(text, plain, false);
    if (a == b) return true;
    printf("  %s: [%s]\n   ours ", name, text.c_str()); for (auto & w : a) printf(" <%s>", w.c_str());
    printf("\n   regex"); for (auto & w : b) printf(" <%s>", w.c_str());
    printf("\n");
    return false;
}

inline int checks(int rounds, unsigned seed) {
    int fails = 0;
    static const std::vector<std::string> bits = {"a", "b", "z", "s", "t", "re", "VE", "ll", "A", "Z", "M", "'", "'s", "'LL", "é", "É", "ß", "中", "文", "ひ", "カ", "ー", "한",
        "\u0301", "\u093f", "\u0e31", "1", "22", "٣", "½", " ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u3000", "\u0085", "\v", "/", "//", ".", ",", "-", "_", "$", "+", "€", "«", "😀",
        "\u200d", "\u200b", std::string(1, '\x01'), "\x7f", "\ufffd", "\U000e0001", "\xff"};
    for (const auto & k : kinds()) {
        std::mt19937 r(seed);
        bool ok = true;
        for (int i = 0; i < rounds && ok; ++i) {
            std::string t;
            const size_t few = 1 + r() % bits.size(), from = r();   // some texts of a few kinds only: longer runs
            for (int n = 1 + r() % 24; n > 0; --n) t += bits[(from + r() % few) % bits.size()];
            ok = same(k.first, k.second, t);
        }
        printf("%s %s: the same words as std::regex\n", ok ? "PASS" : "FAIL", k.first);
        fails += !ok;
        for (const char * u : {"a", "A", "-", " ", "\n", "7", "é", "中", "\u0301", "aB", "a'", "\x01"}) {
            std::string t, back;
            while (t.size() < 200000) t += u;
            std::thread([&] { for (auto & w : unicode_regex_split(t, k.second, false)) back += w; }).join();   // a server thread's stack
            if (back != t) { ++fails; printf("FAIL %s: a long run of [%s]\n", k.first, u); }
        }
        printf("PASS %s: long runs read to the end\n", k.first);
    }
    return fails;
}
}

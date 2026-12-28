#include "iq3_items_math.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void require(bool yes, const char * what) {
    if (!yes) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}

int main() {
    // The old MMQ uses a fractional scale. The packed IQ3_XXS matvec uses
    // signed integer division with truncation towards zero, twice.
    require(iq3_items_term<true>(1.0f, 1.0f, 0, 3) == 0.0f, "positive IQ3_XXS truncation");
    require(iq3_items_term<true>(1.0f, 1.0f, 0, -3) == 0.0f, "negative IQ3_XXS truncation");
    require(iq3_items_term<true>(1.0f, 1.0f, 2, -7) == -8.0f, "negative IQ3_XXS scale");
    require(iq3_items_term<false>(0.125f, 0.5f, 15, -7) == -13.5625f, "IQ3_S signed integer scale");
    for (int ls = 0; ls < 16; ++ls) {
        for (int dot = -65536; dot <= 65536; ++dot) {
            const float d = 0x1.2fcp-5f, dy = 0x1.bccp-4f;
            require(iq3_items_term<true>(d, dy, ls, dot) == (d * dy) * ((ls * dot + dot / 2) / 2), "XXS term");
            require(iq3_items_term<false>(d, dy, ls, dot) == (d * dy) * ((1 + 2 * ls) * dot), "S term");
        }
    }

    // One 2304-column row: four full 2-block superblocks and one tail.
    // The legacy split-K waves must sum each block first, then reduce waves
    // 0 through 4. The alternate serial ordering loses the two unit terms.
    const float blocks[] = {16777216.0f, 0.0f, -16777216.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    float partials[5] = {};
    for (int b = 0; b < 9; ++b) partials[b / 2 % 5] += blocks[b];
    float sum = 0.0f;
    for (float partial : partials) sum += partial;
    require(sum == 2.0f, "2304-column wave partition");
    const float cancellation[] = {16777216.0f, 1.0f, -16777216.0f, 0.0f};
    require(((0.0f + cancellation[0]) + cancellation[1]) + cancellation[2] == 0.0f, "serial rounding witness");
    require(cancellation[0] + cancellation[2] + cancellation[1] == 1.0f, "partitioned rounding witness");
    std::puts("PASS IQ3 items arithmetic, signed truncation and reduction-order witnesses");
}

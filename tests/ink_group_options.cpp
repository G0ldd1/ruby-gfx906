// CPU-only regression. Compile with -Isrc/kernels and run without a model.
#include "ink_group_options.h"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

int main() {
    struct Case { const char * value; int mask; int limit; };
    const Case cases[] = {
        {nullptr, 0, 0}, {"", 0, 0}, {"0", 0, 0}, {"1", 1, 0}, {"2", 2, 2},
        {"3", 3, 0}, {"4", 0, 4}, {"5", 0, 0}, {"-1", 0, 0}, {"+2", 0, 0},
        {" 3", 0, 0}, {"2 ", 0, 0}, {"03", 0, 0}, {"2x", 0, 0},
        {"4x", 0, 0}, {"999999999999999999999999999999", 0, 0}
    };
    int failures = 0;
    for (const auto & test : cases) {
        for (const char * key : {"G9_INK_GROUP_MASK", "G9_INK_GROUP"}) {
            if (test.value ? setenv(key, test.value, 1) : unsetenv(key)) return 2;
        }
        const int mask = g9::ink_group_mask();
        const int limit = g9::ink_group_override();
        if (mask != test.mask || limit != test.limit) {
            std::printf("FAIL '%s' mask=%d limit=%d expected=%d/%d\n",
                        test.value ? test.value : "unset", mask, limit, test.mask, test.limit);
            ++failures;
        }
    }
    std::printf("%zu cases, %d failures\n", sizeof(cases) / sizeof(cases[0]), failures);
    return failures != 0;
}

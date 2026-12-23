// Lightweight entry point for the same checks as g9-api-test without linking llama-common.
#include "../tools/g9-api.h"
#include <cstdio>
static int checks = 0;
#define CHECK(c, what) do { ++checks; if (!(c)) throw std::runtime_error(what); } while (0)
template<class F> static bool throws(F f) {
    try { f(); } catch (const std::invalid_argument &) { return true; }
    return false;
}
#include "../tools/g9-prompt-cache-test.h"
int main() {
    cache_checks();
    printf("PASS %d prompt cache checks\n", checks);
}

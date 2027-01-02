// CPU only: line_share (engines/hotrod/fast/room.h), how much of its weight copy hotrod makes in the room a context leaves.
#include "room.h"
#include <cstdio>
#include <string>

static int fails = 0;
static void is(const char * what, size_t got, size_t want) {
    const bool ok = got == want;
    fails += !ok;
    printf("%s %s: %zu MiB%s\n", ok ? "PASS" : "FAIL", what, got >> 20, ok ? "" : (", not " + std::to_string(want >> 20)).c_str());
}

int main() {
    constexpr size_t M = (size_t) 1 << 20, whole = 1332 * M, keep = 768 * M, file = 858 * M;
    constexpr size_t autom = file + 2048 * M, forced = file + 1024 * M;   // what the encoder asks for
    const auto f = [&](size_t free, size_t pictures, bool first) { return g9::line_share(free, whole, keep, pictures, first); };
    is("plenty", f(8000 * M, 0, false), whole);
    is("just enough", f(whole + keep, 0, false), whole);
    is("a part", f(1500 * M, 0, false), 732 * M);
    is("too little to bother", f(keep + 20 * M, 0, false), 0);
    is("nothing", f(100 * M, 0, false), 0);
    is("pictures and the whole copy", f(8000 * M, autom, false), whole);
    is("pictures and a part", f(3500 * M, autom, false), (3500 - 858 - 2048 - 16) * M);
    is("no room for pictures: the copy takes it", f(2800 * M, autom, false), whole);
    is("pictures first", f(2800 * M, forced, true), (2800 - 858 - 1024 - 768) * M);
    is("pictures first, nothing left", f(2000 * M, forced, true), 0);
    constexpr size_t least = forced + 384 * M;
    is("pictures on the card and no copy, 196608", g9::line_share(2317 * M, whole, keep, autom, false, least), 0);
    is("that is the squeeze", g9::pictures_squeeze(2317 * M, autom, least, false), 1);
    is("less than that: the encoder goes to the CPU, the copy takes the room", g9::line_share(2200 * M, whole, keep, autom, false, least), whole);
    is("room for both: as before", g9::line_share(3500 * M, whole, keep, autom, false, least), (3500 - 858 - 2048 - 16) * M);
    is("forced: as before", g9::line_share(2317 * M, whole, keep, forced, true, least), 0);
    for (size_t free = 0; free < 6000 * M; free += 7 * M + 4097) {   // whatever is free, what was promised stays free
        const size_t a = f(free, autom, false), b = f(free, forced, true), c = f(free, 0, false);
        if ((a && free - a < keep) || (b && free - b < forced + keep) || (c && free - c < keep) || (free >= autom + 16 * M && free - a < autom)) {
            is("what stays free", free, 0);
            break;
        }
    }
    printf("hotrod-room: %s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}

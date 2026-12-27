#include "device.h"

namespace g9 {

int launch_vram_on();   // launch_vram.cpp

size_t device_free_bytes() {
    static const int on = launch_vram_on();   // every model asks for free memory first; this call also keeps launch_vram.cpp in the link
    static const int logged = on ? fprintf(stderr, "launches: %s%s%s\n", on & 1 ? "arguments in VRAM (G9_R23_KARG=1)" : "", on == 3 ? ", " : "", on & 2 ? "code prefetch (G9_R23_CODE=1)" : "") : 0;
    (void) logged;
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return f;
}

void out_of_vram(size_t bytes) {
    size_t f = 0, t = 0;
    int dev = -1;
    (void) hipMemGetInfo(&f, &t);
    (void) hipGetDevice(&dev);   // a layer split uses two cards: say which one ran out (audit2-split finding 4)
    fprintf(stderr, "\nout of GPU memory on card %d: needed %.0f MB more, %.0f MB free of %.1f GB.\n"
                    "  Try a smaller --ctx, --kv q8_0 (half the KV cache), fewer --slots, --mtp 0, or a smaller quant.\n",
            dev, bytes / 1048576.0, f / 1048576.0, t / 1e9);
    exit(2);
}

size_t device_total_bytes() {
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return t;
}

} // namespace g9

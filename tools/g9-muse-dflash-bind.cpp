// g9-muse-dflash-bind DRAFTER TARGET: can this DFlash-2 drafter bind to this Muse Glimmer target as the
// sidecar's, and what does it cost in VRAM (BL-118.3). CPU only: metadata and the tensor table, no device.
// Exit 0 bound, 1 refused (every reason on stderr), 2 a file would not open.
#include <cstdio>
#include <exception>

#include "gguf_file.h"
#include "muse_dflash_bind.h"

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s DRAFTER.gguf TARGET.gguf\n", argv[0]);
        return 2;
    }
    try {
        g9::GGUFFile drafter, target;
        drafter.open(argv[1]);
        target.open(argv[2]);
        g9::MuseDflashBinding b = g9::muse_dflash_bind(drafter, target);
        std::printf("%s\n", b.summary().c_str());
        for (const g9::MuseDflashBinding::Tensor & t : b.required_tensors) {
            std::printf("tensor %-34s %-10s %s %lld\n", t.name.c_str(), t.type.c_str(), t.dims.c_str(),
                    (long long) t.bytes);
        }
        if (!b.extras_sample.empty()) std::printf("extras: %s\n", b.extras_sample.c_str());
        for (const std::string & e : b.errors) std::fprintf(stderr, "refuse: %s\n", e.c_str());
        if (b.ok()) std::printf("bound: %s -> %s\n", argv[1], argv[2]);
        return b.ok() ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 2;
    }
}

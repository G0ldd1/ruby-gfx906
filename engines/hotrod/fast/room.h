// The VRAM the fast steps take beside the model. They used to take it in the first chat, when a long context or the picture encoder could
// already have it, and the chat then failed. Now q4plug.cpp reserves it while the model loads: the word scores first, without which there
// are no fast steps, then as much of the line copy of the weights as fits. A matrix without its copy is read in its own order: the same
// bits, slower.
#pragma once
#include <algorithm>
#include <cstddef>
namespace g9 {
// How much of the line copy to make. free: what the card has left, whole: the full copy, keep: what must stay free for the first chats.
// pictures: the free VRAM the picture encoder asks for to run on the card, 0 without one. It saves more time there than the copy does, so
// the copy takes what it leaves. Where it would not fit even without a copy it goes to the CPU by itself, and the copy may have that
// room; pictures_first (G9_VISION_GPU=1): it goes on the card in any case. least: with this much free it runs on the card too, if there is
// no copy at all: a picture takes seconds there and minutes on the CPU, and the copy is worth about 2 %.
inline bool pictures_squeeze(size_t free, size_t pictures, size_t least, bool pictures_first) {
    constexpr size_t spare = (size_t) 16 << 20;   // the allocator rounds up
    return pictures && !pictures_first && least && least < pictures && free < pictures + spare && free >= least + spare;
}
inline size_t line_share(size_t free, size_t whole, size_t keep, size_t pictures, bool pictures_first, size_t least = 0) {
    if (pictures_squeeze(free, pictures, least, pictures_first)) return 0;
    constexpr size_t MiB = (size_t) 1 << 20;
    size_t left = keep;
    if (pictures && pictures_first) left = pictures + keep;
    else if (pictures && free >= pictures + 16 * MiB) left = std::max(keep, pictures + 16 * MiB);   // the allocator rounds up
    const size_t n = free > left ? std::min(whole, (free - left) / MiB * MiB) : 0;
    return n < 32 * MiB ? 0 : n;   // a few matrices are not worth a log line
}
size_t line_room();                  // the whole line copy, bytes (exjoin.hip); reads G9_LINE80_LAYERS and G9_LINE80_IN
bool line_reserve(size_t bytes);     // this much of it and no more; 0: none. False: the card has no such block, and there is no copy
namespace short330 {
size_t room();                       // the word scores, bytes (short330.hip)
bool reserve();
}
void ple_forget();                   // a pass that failed leaves n-gram rows asked for: a slot that starts again drops them (qwen4_host.inc)
}

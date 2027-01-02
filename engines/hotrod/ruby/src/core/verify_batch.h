// Target rows are slot-major. Each lane starts with its pending token, then
// the proposal tokens. Origins (lookup or head) belong to the caller.
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>

namespace g9 {

class VerifyBatch {
public:
    static constexpr int max_slots = 4;
    static constexpr int max_rows = 8;
    static constexpr int max_drafts = 3;
    struct Lane { int slot, first, width; };

    void add(int slot, int32_t pending, const int32_t *draft, int depth) {
        if (slot < 0 || slot >= max_slots || count >= max_slots || depth < 1 || depth > max_drafts || !draft || rows + depth + 1 > max_rows)
            throw std::invalid_argument("invalid speculative batch shape");
        for (int i = 0; i < count; ++i)
            if (lanes[i].slot == slot) throw std::invalid_argument("duplicate speculative slot");
        lanes[count++] = {slot, rows, depth + 1};
        for (int i = 0; i <= depth; ++i, ++rows) {
            tokens[rows] = i ? draft[i - 1] : pending;
            slots[rows] = slot;
            offsets[rows] = i;
        }
    }

    void check_commits(const int *keep) const {
        for (int i = 0; i < count; ++i)
            if (keep[i] < 1 || keep[i] > lanes[i].width)
                throw std::invalid_argument("invalid speculative commit length");
    }
    int count = 0, rows = 0;
    std::array<Lane, max_slots> lanes{};
    std::array<int32_t, max_rows> tokens{};
    std::array<int, max_rows> slots{}, offsets{};
};

} // namespace g9

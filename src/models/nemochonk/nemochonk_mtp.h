#pragma once
#include <cstdint>

namespace g9 {

struct NemoMtpStats {
    int cycles = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0, rollback_ms = 0;
    void report() const;
};

// The first token is always valid. The bonus is present only on a draft hit.
struct NemoMtpResult {
    int32_t first, bonus;
};

class NemoChonk;

// Consume the verified bonus before advancing the target again. Callers still
// apply EOG, text stops and length limits to every individual output.
struct NemoGreedy {
    NemoMtpStats stats;
    int32_t next = -1, bonus = -1;
    void advance(NemoChonk & model, int32_t committed);
};

} // namespace g9

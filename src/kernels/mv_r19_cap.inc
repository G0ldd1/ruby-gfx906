bool r19_draft_allowed(const V4Layout & L) { return !g_generic && waves_for(L) == 1; }

// Measured v4 launches only. cap.txt reports grid.x * block.x = rows * S.
// These Q8 and BF16 kernels have zero fixed LDS (meta_r17_dm.tsv).
static size_t r19_mv_lds(const V4Layout & L, int nt, int S, int ks, bool stock = true) {
    const size_t red = nt * S * 64 * sizeof(float);
    if (!stock || ks != 1 || !r19_cap() || L.N != L.n_rg * 64) return red;
    int w = 0;
    if (L.type == GGML_TYPE_Q8_0) {
        if (S == 1 && L.N == 98304 && nt == 1) w = 4;
        if (S == 1 && L.N == 248320 && nt <= 6) {
            static constexpr int head[] = {0, 4, 12, 4, 4, 8, 12};
            w = head[nt];
        }
        if (S == 8 && L.N == 12288) {
            if (nt == 1) w = 8;
            if (nt == 2 || nt == 3 || nt == 6) w = 16;
            if (nt == 5) w = 24;
        }
        if (S == 8 && L.N == 2048) {
            if (nt == 1 || nt == 3) w = 8;
            if (nt == 8) w = 12;
        }
        if (S == 8 && L.N == 8192 && (nt == 1 || nt == 3)) w = 16;
    } else if (L.type == GGML_TYPE_BF16 && S == 8 && L.N == 8192) {
        if (nt == 1) w = 8;
        if (nt == 2) w = 12;
    }
    return r19_lds(w, 64 * S, 0, red);
}

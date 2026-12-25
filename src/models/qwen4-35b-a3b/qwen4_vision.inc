void Qwen35::q4_record_pool_positions(int pbase, int nt) {
    if (!q4_pool_pos_.p) return;   // Text-only sessions need no position table.
    const int pool = c_.idx_pool;
    const int first = (pbase + pool - 1) / pool;
    const int count = (pbase + nt + pool - 1) / pool - first;
    if (count > 0)
        for (int side = 0; side < (split_ ? 2 : 1); ++side) {   // layer split: both cards' tables (img_pos_ follows the card)
            if (side) swap_side();
            k_q4_pool_positions<<<(count + 63) / 64, 64, 0, st_>>>(
                q4_pool_pos_.as<int4>(), first, count, pool, pbase, pos_off_,
                reinterpret_cast<const int4 *>(img_pos_));
            if (side) swap_side();
        }
}

const float * Qwen35::q4_prefill_image(const float * embd, int nx, int ny, bool mtp_pairs) {
    if (nx < 1 || ny < 1) throw std::runtime_error("qwen4: image has no rows");
    if (int64_t(nx) * ny > o_.n_ctx - n_past_) throw std::runtime_error("qwen4: context full");
    const int n = nx * ny, E = c_.n_embd, HW = c_.hcw();
    const int capacity = std::max(1, pm_);
    const int chunks = (n + capacity - 1) / capacity;
    const bool use_mtp = mtp_on_ && mtp_pairs;

    const int p = n_past_ + pos_off_;
    std::vector<int4> positions(n);
    for (int i = 0; i < n; ++i) positions[i] = make_int4(p, p + i / nx, p + i % nx, 0);
    if (idx_on_ && !q4_pool_pos_.p) {
        dg_.invalidate();
        for (int side = 0; side < (split_ ? 2 : 1); ++side) {
            if (side) swap_side();
            q4_pool_pos_.alloc((size_t) ((o_.n_ctx + c_.idx_pool - 1) / c_.idx_pool) * sizeof(int4));
            if (side) swap_side();
        }
        q4_record_pool_positions(0, n_past_);   // Position of every pool that began in the text prefix.
    }

    const int base[4] = {0, 0, 0, 0};   // Attention reads the per-row positions from img_pos_.
    int start = 0;
    try {
        for (int i = 0; i < chunks; ++i) {
            const int left = chunks - i, nt = (n - start + left - 1) / left;
            const float * rows = embd + (size_t) start * E;
            go_far();   // layer split: the first layers' card (no-op on one card)
            if (pm_ > 0) gemm_->begin();
            set_img_pos(positions.data() + start, (size_t) nt * sizeof(int4));
            q4_embed(rows, nt);
            if (c_.ple_layer >= 0) ple_prep(nullptr, nt);
            q4_body(nt, base, n_past_, pm_ > 0 ? 2 : 0);
            if (c_.ple_layer >= 0) ple_commit(nullptr, nt);
            if (clef_dst_) clef_append(nt);
            else if (i + 1 == chunks)
                mv(q4_lm(f_), xn_.as<float>() + (size_t) (nt - 1) * E, E, logits_.as<float>(), 1);
            if (use_mtp) {
                const size_t row_bytes = (size_t) HW * sizeof(float);
                G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, row_bytes, hipMemcpyDeviceToDevice, st_));
                if (nt > 1)
                    G9_CK(hipMemcpyAsync(hcat_.as<float>() + HW, hbuf_.p, (nt - 1) * row_bytes, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(hpend_.p, hbuf_.as<float>() + (size_t) (nt - 1) * HW, row_bytes, hipMemcpyDeviceToDevice, st_));
                q4_mtp(hcat_.as<float>(), nullptr, nt, n_past_, false, rows);
            }
            img_pos_ = nullptr;
            n_past_ += nt;
            start += nt;
            kvh_flush();
        }
        G9_CK(hipStreamSynchronize(st_));   // Keep the host image rows/positions alive through their copies.
    } catch (...) {
        img_pos_ = nullptr;
        (void) hipStreamSynchronize(st_);
        throw;
    }
    last_n_ = 0;
    pos_off_ += std::max(nx, ny) - n;
    return logits_.as<float>();
}

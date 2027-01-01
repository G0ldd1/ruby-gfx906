namespace {
// Native GGUF blocks, matching ggml's Q8_0 and Q4_K row dequantization.
// Trunk and sidecar have independent tables, even when their shapes agree.
__global__ void mtp_embedding(const uint8_t * row, float * dst, int n, bool q8) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (q8) {
        const auto * b = row + (i / 32) * 34;
        dst[i] = __half2float(*reinterpret_cast<const __half *>(b)) * int8_t(b[2 + i % 32]);
    } else {
        const auto * b = row + (i / 256) * 144;
        const auto * d = reinterpret_cast<const __half *>(b);
        const auto * scales = b + 4;
        const int j = (i / 32) % 8;
        const int scale = j < 4 ? scales[j] & 63 : (scales[j+4] & 15) | ((scales[j-4] >> 6) << 4);
        const int offset = j < 4 ? scales[j+4] & 63 : (scales[j+4] >> 4) | ((scales[j] >> 6) << 4);
        const int q = (b[16 + (j/2)*32 + i%32] >> (4*(j%2))) & 15;
        dst[i] = (__half2float(d[0]) * scale) * q - __half2float(d[1]) * offset;
    }
}
__global__ void mtp_argmax(const float * logits, int n, int * ids) {
    __shared__ float values[block];
    __shared__ int indices[block];
    const int t = threadIdx.x;
    logits += size_t(blockIdx.x) * n;
    float best = -INFINITY;
    int at = n;
    for (int i = t; i < n; i += block) {
        const float v = logits[i];
        if (!isfinite(v)) { best = INFINITY; at = -1; break; }
        if (v > best) { best = v; at = i; }
    }
    values[t] = best;
    indices[t] = at;
    for (int k = block / 2; k; k /= 2) {
        __syncthreads();
        if (t < k && (values[t+k] > values[t] ||
                      (values[t+k] == values[t] && indices[t+k] < indices[t]))) {
            values[t] = values[t+k];
            indices[t] = indices[t+k];
        }
    }
    if (!t) ids[blockIdx.x] = indices[0];
}
__global__ void mtp_argmax_val(const float * logits, int n, int v_off, NemoArgmax * out) {
    __shared__ float values[block];
    __shared__ int indices[block];
    const int t = threadIdx.x;
    logits += size_t(blockIdx.x) * n;
    float best = -INFINITY;
    int at = n;
    for (int i = t; i < n; i += block) {
        const float v = logits[i];
        if (!isfinite(v)) { best = INFINITY; at = -1; break; }
        if (v > best) { best = v; at = i; }
    }
    values[t] = best;
    indices[t] = at;
    for (int k = block / 2; k; k /= 2) {
        __syncthreads();
        if (t < k && (values[t+k] > values[t] ||
                      (values[t+k] == values[t] && indices[t+k] < indices[t]))) {
            values[t] = values[t+k];
            indices[t] = indices[t+k];
        }
    }
    if (!t) out[blockIdx.x] = {values[0], indices[0] < 0 ? -1 : indices[0] + v_off};
}
__global__ void join_rows(const float * a, const float * b, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t row = blockIdx.y;
    out[row * 2 * n + i] = a[row * n + i];
    out[row * 2 * n + n + i] = b[row * n + i];
}
__global__ void broadcast_latent(const float * x, float * rows, int width, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) rows[blockIdx.y * width + i] = x[(blockIdx.y / top) * width + i];
}

} // namespace

void NemoMtpStats::report() const {
    if (cycles) fprintf(stderr, "NemoChonk MTP cycles=%d accepted=%d rejected=%d acceptance=%.2f%%"
        " draft_ms/cycle=%.4f verify_ms/cycle=%.4f rollback_ms/cycle=%.4f\n",
        cycles, accepted, cycles - accepted, 100.0 * accepted / cycles,
        draft_ms / cycles, verify_ms / cycles, rollback_ms / cycles);
}

bool NemoChonk::has_draft() const { return impl_->has_draft(); }

NemoMtpResult NemoChonk::verify_pair(int32_t committed, NemoMtpStats & stats) {
    return impl_->verify_pair(committed, stats);
}

void NemoGreedy::advance(NemoChonk & model, int32_t committed) {
    if (bonus >= 0) { next = bonus; bonus = -1; return; }
    const auto result = model.verify_pair(committed, stats);
    next = result.first;
    bonus = result.bonus;
}

void NemoChonk::Impl::prepare_pair() {
    const size_t n = cfg.scratch_width(), top = cfg.active_experts;
    if (n < size_t(2*cfg.width)) throw std::runtime_error("NemoChonk MTP needs two embedding rows");
    const size_t bytes = state_bytes + 2 * sizeof(float) * (10*n + cfg.streams*cfg.width +
        cfg.vocab + top*(cfg.max_ff() + cfg.latent + 2)) + 2*top*q8_bytes((n+31)/32*32);
    if (device_free_bytes() < bytes + NemoChonkFit::reserve)
        throw std::runtime_error("NemoChonk MTP pair workspace exceeds available VRAM");
    pair_memory.alloc(bytes);
    if (n_cards == 2) {
        winners_pair.alloc(2);
        draft->winners_pair.alloc(1);
    } else {
        winners.alloc(2);
        draft->winners.alloc(1);
    }
    // the tables are extra: leave the prompt pass its smallest piece, or prompts are read a token at a time
    const size_t prompt = batch_bytes(cfg, context, true, small_chunk) + (size_t(512) << 20);   // 512 MB: the GEMM's, as in start_batch
    for (Impl * m : {this, draft.get()}) {
        const auto & emb = *m->embedding_table;
        if ((emb.type == GGML_TYPE_Q8_0 || emb.type == GGML_TYPE_Q4_K) &&
            device_free_bytes() > emb.nbytes + prompt + (size_t(32) << 20)) {
            m->device_embedding.alloc(emb.nbytes);
            G9_CK(hipMemcpy(m->device_embedding.p, m->file.data(emb), emb.nbytes, hipMemcpyHostToDevice));
        }
    }
    // Probe actual nt=2 dispatch without executing the graph. Spill limits and
    // environment overrides can otherwise silently split a v4 projection.
    int row = 0, v4 = 0, stacks = 0;
    for (const auto & item : tensors) {
        const auto & m = item.second;
        if (!m.L.blck || !m.quant()) continue;
        if (m.L.n_mat > 1) {
            if (m.L.row) throw std::runtime_error("NemoChonk MTP experts require v4");
            ++stacks;
        } else if (m.L.row) ++row;
        else ++v4;
    }
    if (DGraphs::enabled()) {
        hipGraph_t probe = nullptr;
        G9_CK(hipStreamBeginCapture(s(), hipStreamCaptureModeRelaxed));
        for (const auto & item : tensors) {
            const auto & m = item.second;
            if (m.L.blck && m.quant() && m.L.n_mat == 1)
                mv_q8(m, 0, pair_memory.p, m.L.K/32, pair_memory.as<float>() + 2*n, m.L.N, 2, s());
        }
        G9_CK(hipStreamEndCapture(s(), &probe));
        size_t nodes = 0;
        G9_CK(hipGraphGetNodes(probe, nullptr, &nodes));
        G9_CK(hipGraphDestroy(probe));
        if (nodes != size_t(row + v4))
            throw std::runtime_error("NemoChonk MTP needs one launch per nt=2 projection; check G9_V4_NT1 and spill limits");
    }
    fprintf(stderr, "NemoChonk nt=2 ROW=%d v4=%d expert_stacks=%d shared_q8=1 dispatch_probe=%s\n",
            row, v4, stacks, DGraphs::enabled() ? "passed" : "graphs-disabled");
    fprintf(stderr, "NemoChonk MTP workspace=%zu snapshot=%zu embeddings=%zu free_after=%zu\n",
            bytes, state_bytes, device_embedding.n + draft->device_embedding.n, device_free_bytes());
}

void NemoChonk::Impl::pair_layers(bool sparse0, bool sparse1, int limit) {
    const int e = cfg.width, top = cfg.active_experts, n = cfg.scratch_width();
    auto * saved = pair_memory.as<float>();
    float * cursor = saved + state_bytes / sizeof(float);
    auto take = [&](int width) { float * p = cursor; cursor += 2*width; return p; };
    float * x[10];
    for (auto & v : x) v = take(n);
    float * residual = take(cfg.streams*e), * rows = take(cfg.vocab);
    pair_rows = rows;
    float * up = take(top*cfg.max_ff()), * down = take(top*cfg.latent), * mix = take(top);
    int * ids = reinterpret_cast<int *>(take(top));
    void * q8 = cursor;
    auto project2 = [&](const float * input, std::initializer_list<Projection> jobs) {
        const int k = jobs.begin()->weight->L.K;
        bool prepared = false;
        for (const auto & job : jobs) {
            const auto & m = *job.weight;
            if (m.L.K != k) throw std::logic_error("NemoChonk MTP projection group width mismatch");
            if (m.quant()) {
                if (!prepared) quantize_q8_1(input, q8, k, 2, s());
                prepared = true;
                mv_q8(m, 0, q8, k/32, job.out, m.L.N, 2, s());
            } else mv_f32(m, 0, input, k, job.out, m.L.N, 2, s());
        }
    };
    auto read2 = [&](const float * hc, const float * weight, float * dst) {
        weighted_read<<<dim3(grid(e), 2), block, 0, s()>>>(residual, hc, dst, e);
        norm<<<2, block, 0, s()>>>(dst, weight, nullptr, cfg.rms_eps, e);
    };
    auto write2 = [&](const HyperWeights & hw) {
        weighted_write<<<dim3(grid(e), 2), block, 0, s()>>>(residual, x[0], hw.write, hw.mix, e);
    };
    replicate<<<dim3(grid(e), 2), block, 0, s()>>>(work[0], residual, e);
    for (int i = 0; i < cfg.layers; ++i) {
        const auto & w = layer_weights[i];
        auto & cache = layers[i];
        read2(w.attn.read, w.attn_norm, x[0]);
        if (cfg.expert_ff[i]) read2(w.hc_moe_read, w.ffn_pre_exp_norm, x[1]);
        if (!cfg.kv_heads[i]) {
            const int h = cfg.gdp_heads, d = cfg.state_width, v = cfg.value_width;
            project2(x[0], {{w.attn_q, x[2]}, {w.attn_k, x[3]}, {w.attn_v, x[4]},
                            {w.ssm_alpha, x[5]}, {w.ssm_beta, x[6]}, {w.attn_gate, x[7]}});
            convolve_rows<<<grid(cfg.conv_channels()), block, 0, s()>>>(x[2], x[3], x[4], d*h, 3*d*h, 3*v*h,
                w.ssm_conv1d, cache.history, x[8], 2, saved + (cache.history - memory.as<float>()));
            gdp<<<dim3(h,v), d, 0, s()>>>(cache.state, x[8], x[5], x[6], w.ssm_a, w.ssm_dt_bias,
                cfg.decay_min, x[7], x[9], h, 2, saved + (cache.state - memory.as<float>()));
            norm<<<2*h, block, 0, s()>>>(x[9], nullptr, nullptr, cfg.rms_eps, v);
            combine<true><<<dim3(grid(h*v), 2), block, 0, s()>>>(x[9], w.ssm_norm, h*v);
            project2(x[9], {{w.attn_output, x[0]}});
            allreduce(x[0], size_t(2) * e);
        } else {
            const int d = cfg.head_dim, index = cfg.index_dim;
            if (sparse1)
                project2(x[0], {{w.attn_q,x[2]}, {w.attn_k,x[3]}, {w.attn_v,x[4]}, {w.indexer_attn_k,x[5]}, {w.indexer_proj,x[6]}});
            else
                project2(x[0], {{w.attn_q,x[2]}, {w.attn_k,x[3]}, {w.attn_v,x[4]}, {w.indexer_attn_k,x[5]}});
            norm<<<2, block, 0, s()>>>(x[5], w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
            if (sparse1) {
                norm<<<2, block, 0, s()>>>(x[0], w.indexer_q_norm, w.indexer_q_norm_bias, cfg.index_eps, e);
                project2(x[0], {{w.indexer_attn_q_b, x[7]}});
            }
            // Each row reads the live device cursor. The row crossing index_top
            // can be sparse while the preceding row still uses dense attention.
            for (int r = 0; r < 2; ++r) {
                const int * position = step_params.pos(r);
                put_half<<<grid(d), block, 0, s()>>>(x[3]+r*d, cache.k, d, position);
                put_half<<<grid(d), block, 0, s()>>>(x[4]+r*d, cache.v, d, position);
                put_half<<<grid(index), block, 0, s()>>>(x[5]+r*index, cache.idx, index, position);
                const bool sparse = r ? sparse1 : sparse0;
                if (sparse) {
                    index_scores<<<context, block, 0, s()>>>(x[7]+r*index*cfg.index_heads, x[6]+r*cfg.index_heads,
                        cache.idx, device_scores, index, cfg.index_heads, position);
                    select_keys<<<1, block, 0, s()>>>(device_scores, device_positions, position,
                        cfg.index_top, 0, 0, index_nonfinite_dev.as<int>());
                }
                launch_nemo_attention(x[2]+r*d*cfg.heads, cache.k, cache.v, sparse ? device_positions : nullptr, attention_partials,
                                      x[8]+r*d*cfg.heads, cfg.heads, d, limit, position, 0, 1, s());
            }
            project2(x[8], {{w.attn_output, x[0]}});
            allreduce(x[0], size_t(2) * e);
        }
        write2(w.attn);
        if (!cfg.dense_ff[i] && !cfg.expert_ff[i]) continue;
        read2(w.ffn.read, w.ffn_norm, x[0]);
        if (const int dense = cfg.dense_ff[i]) {
            project2(x[0], {{w.ffn_up, x[2]}});
            relu_square<<<dim3(grid(dense), 2), block, 0, s()>>>(x[2], dense);
            project2(x[2], {{w.ffn_down, x[0]}});
            allreduce(x[0], size_t(2) * e);
        } else {
            const int h = cfg.expert_ff[i], l = cfg.latent;
            project2(x[1], {{w.ffn_gate_inp, x[3]}, {w.ffn_latent_down, x[4]}});
            route<<<2, block, 0, s()>>>(x[3], w.exp_probs_b_bias, cfg.experts, top,
                cfg.norm_experts, cfg.bias_on_logits, cfg.expert_scale, ids, mix);
            broadcast_latent<<<dim3(grid(l), 2*top), block, 0, s()>>>(x[4], down, l, top);
            quantize_q8_1(down, q8, l, 2*top, s());
            if (!mv_q8_ids(*w.ffn_up_exps, ids, 2*top, q8, l/32, up, h, s()))
                throw std::runtime_error("NemoChonk MTP expert up layout");
            relu_square<<<dim3(grid(h), 2*top), block, 0, s()>>>(up, h);
            quantize_q8_1(up, q8, h, 2*top, s());
            if (!mv_q8_ids(*w.ffn_down_exps, ids, 2*top, q8, h/32, down, l, s()))
                throw std::runtime_error("NemoChonk MTP expert down layout");
            for (int r = 0; r < 2; ++r)
                expert_sum<<<grid(l), block, 0, s()>>>(down+r*top*l, mix+r*top, x[4]+r*l, l, top);
            allreduce(x[4], size_t(2) * l);
            norm<<<2, block, 0, s()>>>(x[4], w.ffn_routed_norm, nullptr, cfg.rms_eps, l);
            project2(x[4], {{w.ffn_latent_up, x[5]}});
            project2(x[0], {{w.ffn_up_shexp, x[2]}});
            relu_square<<<dim3(grid(h), 2), block, 0, s()>>>(x[2], h);
            project2(x[2], {{w.ffn_down_shexp, x[0]}});
            allreduce(x[0], size_t(2) * e);
            combine<false><<<dim3(grid(e), 2), block, 0, s()>>>(x[0], x[5], e);
        }
        write2(w.ffn);
    }
    read2(head_read, output_norm, x[0]);
    project2(x[0], {{head, rows}});
    if (n_cards == 2)
        mtp_argmax_val<<<2, block, 0, s()>>>(rows, cfg.vocab, rank * cfg.vocab, reinterpret_cast<NemoArgmax *>(work[1]));
    else
        mtp_argmax<<<2, block, 0, s()>>>(rows, cfg.vocab, reinterpret_cast<int *>(work[1]));
}

NemoMtpResult NemoChonk::Impl::verify_pair(int32_t committed, NemoMtpStats & stats) {
    int32_t top[2];
    const int proposed = verify(committed, stats, top);
    const bool hit = top[0] == proposed;
    settle(hit, stats);
    return {top[0], hit ? top[1] : -1};
}

void NemoChonk::Impl::verify_local(int32_t committed, int32_t proposed, bool sparse0, bool sparse1, int limit) {
    const int tokens[] = {committed, proposed}, positions[] = {pos, pos+1};
    const int e = cfg.width;
    step_params.set_n(s(), 2, tokens, positions);
    for (int r = 0; r < 2; ++r) {
        if (device_embedding.p) {
            mtp_embedding<<<grid(e), block, 0, s()>>>(device_embedding.as<uint8_t>() +
                size_t(tokens[r])*embedding_table->row_bytes(), work[0]+r*e, e, embedding_table->type == GGML_TYPE_Q8_0);
        } else {
            if (r) G9_CK(hipStreamSynchronize(s())); // pinned_tokens holds one row
            embedding_row(tokens[r], pinned_tokens.data);
            G9_CK(hipMemcpyAsync(work[0]+r*e, pinned_tokens.data, e*sizeof(float), hipMemcpyHostToDevice, s()));
        }
    }
    if (sparse1) G9_CK(hipMemsetAsync(index_nonfinite_dev.p, 0, sizeof(int), s()));
    auto run = [&] { pair_layers(sparse0, sparse1, limit); };
    if (DGraphs::enabled())
        graphs.launch(DGraphs::key(2, (limit << 2) | (int(sparse1) << 1) | int(sparse0)), s(), run);
    else run();
    if (n_cards == 2)
        G9_CK(hipMemcpyAsync(winners_pair.data, work[1], 2*sizeof(NemoArgmax), hipMemcpyDeviceToHost, s()));
    else
        G9_CK(hipMemcpyAsync(winners.data, work[1], 2*sizeof(int), hipMemcpyDeviceToHost, s()));
    if (sparse1) G9_CK(hipMemcpyAsync(index_nonfinite_host.data, index_nonfinite_dev.p, sizeof(int), hipMemcpyDeviceToHost, s()));
    G9_CK(hipGetLastError());
    G9_CK(hipStreamSynchronize(s()));
    if (sparse1 && *index_nonfinite_host.data) throw std::runtime_error("NemoChonk MTP non-finite index score");
}

int32_t NemoChonk::Impl::verify(int32_t committed, NemoMtpStats & stats, int32_t top[2]) {
    if (!draft || !pos || draft->pos != pos - 1 || pos + 2 > context)
        throw std::logic_error("NemoChonk MTP needs aligned caches and two available rows");
    check_token(committed);
    using clock = std::chrono::steady_clock;
    auto elapsed = [](auto start) { return std::chrono::duration<double, std::milli>(clock::now() - start).count(); };
    auto start = clock::now();
    int32_t proposed = -1;
    if (peer) {
        run_both([&](Impl & m) { m.draft->predict(committed, m.work[0], true); });
        proposed = merge_nemochonk_argmax(draft->winners_pair.data[0], peer->draft->winners_pair.data[0]);
        if (proposed < 0) throw std::runtime_error("NemoChonk draft produced non-finite logits");
    } else {
        proposed = draft->predict(committed, work[0], true);
    }
    stats.draft_ms += elapsed(start);
    start = clock::now();
    const bool sparse0 = pos >= cfg.index_top, sparse1 = pos+1 >= cfg.index_top;
    const int limit = std::min(cfg.index_top, pos+1 < 32 ? 32 : pos+1 < 128 ? 128 : pos+1 < 512 ? 512 : cfg.index_top);
    run_both([&](Impl & m) { m.verify_local(committed, proposed, sparse0, sparse1, limit); });
    if (peer) {
        top[0] = merge_nemochonk_argmax(winners_pair.data[0], peer->winners_pair.data[0]);
        top[1] = merge_nemochonk_argmax(winners_pair.data[1], peer->winners_pair.data[1]);
    } else {
        top[0] = winners.data[0];
        top[1] = winners.data[1];
    }
    if (top[0] < 0 || top[1] < 0) throw std::runtime_error("NemoChonk MTP non-finite target logits");
    stats.verify_ms += elapsed(start);
    pending_draft = proposed;
    return proposed;
}

void NemoChonk::Impl::settle_local(int32_t proposed, bool hit) {
    const int e = cfg.width;
    // The first work vector in the pair arena holds both normalized hidden rows.
    const auto * hidden = pair_memory.as<float>() + state_bytes/sizeof(float);
    if (hit) {
        draft->predict(proposed, hidden, false);
    } else {
        G9_CK(hipMemcpyAsync(memory.p, pair_memory.p, state_bytes, hipMemcpyDeviceToDevice, s()));
        G9_CK(hipStreamSynchronize(s()));
    }
    G9_CK(hipMemcpyAsync(work[0], hidden + (hit ? e : 0), e*sizeof(float), hipMemcpyDeviceToDevice, s()));
    G9_CK(hipStreamSynchronize(s()));
    pos += hit ? 2 : 1; // stale indexed rows are invisible until overwritten
}

void NemoChonk::Impl::settle(bool hit, NemoMtpStats & stats) {
    if (pending_draft < 0) throw std::logic_error("NemoChonk MTP: settle without verify");
    const int proposed = pending_draft;
    pending_draft = -1;
    using clock = std::chrono::steady_clock;
    auto elapsed = [](auto start) { return std::chrono::duration<double, std::milli>(clock::now() - start).count(); };
    ++stats.cycles;
    stats.accepted += hit;
    auto start = clock::now();
    if (peer) {
        run_both([&](Impl & m) { m.settle_local(proposed, hit); });
        const double ms = elapsed(start);
        if (hit) stats.draft_ms += ms;
        else stats.rollback_ms += ms;
    } else {
        const int e = cfg.width;
        const auto * hidden = pair_memory.as<float>() + state_bytes/sizeof(float);
        if (hit) {
            draft->predict(proposed, hidden, false);
            stats.draft_ms += elapsed(start);
        } else {
            G9_CK(hipMemcpyAsync(memory.p, pair_memory.p, state_bytes, hipMemcpyDeviceToDevice, s()));
            G9_CK(hipStreamSynchronize(s()));
            stats.rollback_ms += elapsed(start);
        }
        start = clock::now();
        G9_CK(hipMemcpyAsync(work[0], hidden + (hit ? e : 0), e*sizeof(float), hipMemcpyDeviceToDevice, s()));
        G9_CK(hipStreamSynchronize(s()));
        stats.verify_ms += elapsed(start);
        pos += hit ? 2 : 1; // stale indexed rows are invisible until overwritten
    }
    if (getenv("G9_NEMO_TRACE")) {
        const int32_t target = peer ? merge_nemochonk_argmax(winners_pair.data[0], peer->winners_pair.data[0]) : winners.data[0];
        fprintf(stderr, "draft=%d target=%d accepted=%d\n", proposed, target, int(hit));
    }
}

void NemoChonk::Impl::pair_logits(int row, float * dst) {
    if (peer) {
        run_both([&](Impl & m) {
            float * out = m.rank == 0 ? dst : m.rank_logits.data();
            G9_CK(hipMemcpyAsync(out, m.pair_rows + size_t(row) * m.cfg.vocab,
                                 size_t(m.cfg.vocab) * sizeof(float), hipMemcpyDeviceToHost, m.s()));
            G9_CK(hipStreamSynchronize(m.s()));
        });
        std::memcpy(dst + cfg.vocab, peer->rank_logits.data(), size_t(cfg.vocab) * sizeof(float));
        return;
    }
    G9_CK(hipMemcpyAsync(dst, pair_rows + size_t(row) * cfg.vocab, cfg.vocab * sizeof(float), hipMemcpyDeviceToHost, s()));
    G9_CK(hipStreamSynchronize(s()));
}

// The head's KV rows for a run of prompt tokens read in one batch. hid[t]: the trunk's normalized output before token t
// (row 0 from the chunk before). predict() does the same a token at a time.
void NemoChonk::Impl::ingest(const int32_t * ids, int nt, const float * hid, Batch & b, hipStream_t st) {
    const int e = cfg.width, d = cfg.head_dim, index = cfg.index_dim;
    const auto & w = layer_weights.back();
    auto & cache = layers.back();
    for (int t = 0; t < nt; ++t) embedding_row(ids[t], b.draft_tokens.data + size_t(t)*e);
    float * emb = b.work[2], * h = b.work[3], * pair = b.work[4], * x = b.work[5];
    G9_CK(hipMemcpyAsync(emb, b.draft_tokens.data, size_t(nt)*e*sizeof(float), hipMemcpyHostToDevice, st));
    G9_CK(hipMemcpyAsync(h, hid, size_t(nt)*e*sizeof(float), hipMemcpyDeviceToDevice, st));
    auto rms = [&](float * v, const float * weight) { norm<<<nt, block, 0, st>>>(v, weight, nullptr, cfg.rms_eps, e); };
    rms(emb, w.nextn_enorm);
    rms(h, w.nextn_hnorm);
    join_rows<<<dim3(grid(e), nt), block, 0, st>>>(emb, h, pair, e);
    b.gemm.run(*w.nextn_eh_proj, pair, 2*e, x, e, nt);
    rms(x, w.attn_norm);
    const DevMat * mats[3] = {w.attn_k, w.attn_v, w.indexer_attn_k};
    float * outs[3] = {b.work[6], b.work[7], b.work[8]};
    b.gemm.run_multi(mats, 3, x, e, outs, nt);
    norm<<<nt, block, 0, st>>>(outs[2], w.indexer_k_norm, w.indexer_k_norm_bias, cfg.index_eps, index);
    put_half<<<grid(nt*d), block, 0, st>>>(outs[0], cache.k + size_t(pos)*d, nt*d);
    put_half<<<grid(nt*d), block, 0, st>>>(outs[1], cache.v + size_t(pos)*d, nt*d);
    put_half<<<grid(nt*index), block, 0, st>>>(outs[2], cache.idx + size_t(pos)*index, nt*index);
    pos += nt;
}

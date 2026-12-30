# Fold-KV v4.1 (`--kv fold`)

Fold-KV v4.1 is an opt-in, reversible hot/cold KV cache compression runtime for AMD Instinct MI50 (`gfx906` / Wave64). It keeps recent tokens and attention sinks in a compact FP16 ring buffer, compresses aged-out cold pages into a pre-RoPE 3-bit KIVI archive on GPU, and retrieves only the most relevant cold pages per decode step (or feeds an existing model-native sparse indexer).

Default behavior (`--kv f16`) is completely unchanged. When `--kv fold` is passed, Ruby automatically chooses whichever representation uses less VRAM for the requested context length—Fold-KV v4.1 above the memory crossover point, or a configurable fallback KV format (`f16` by default, or `--fallback-kv`) below it.

---

## 1. Mathematical Formulation

### 1.1 Hot / Cold Partitioning
Each folded attention layer splits sequence positions $t \in [0, n_{\text{kv}})$ into:
- **Attention sinks**: $t \in [0, S)$, with $S = 4$, pinned permanently in FP16.
- **Cold pages**: contiguous 64-token pages ($B = 64$, matching one Wave64) indexed by $c \in [0, M)$, covering positions $[S + cB,\; S + (c+1)B)$. A page is packed once it ages past the hot window of $W = 4$ pages ($W \cdot B = 256$ tokens), so the number of packed cold pages is:
  $$M = \max\!\left(0,\; \left\lfloor \frac{n_{\text{kv}} - S - W B}{B} \right\rfloor\right)$$
- **Hot tail**: the remaining recent tokens $[S + MB,\; n_{\text{kv}})$, kept directly in the FP16 ring buffer (`FOLD_HOT_RING_CAP = S + 1024 = 1028` rows, indexed via `pos < S ? pos : S + ((pos - S) & 1023)`).

### 1.2 Pre-RoPE Inverse Rotation & KIVI-3 Cold Archive
Standard post-RoPE keys rotate with position $t$, which inflates per-channel dynamic range across a 64-token page. Before packing page $c$, `k_fold_v4_pack_batch` applies the exact inverse RoPE rotation on the rotated subspace $[0, d_r)$:
$$\begin{pmatrix} k^{\text{pre}}_{t, i} \\ k^{\text{pre}}_{t, i + d_r/2} \end{pmatrix} = \begin{pmatrix} \cos(t\theta_i) & \sin(t\theta_i) \\ -\sin(t\theta_i) & \cos(t\theta_i) \end{pmatrix} \begin{pmatrix} k^{\text{post}}_{t, i} \\ k^{\text{post}}_{t, i + d_r/2} \end{pmatrix}, \qquad \theta_i = \text{base}^{-2i / d_r}$$
Channels $j \ge d_r$ (including all channels on NoPE layers where $d_r = 0$) pass through unchanged.

Mean-centered 8-level optimal Gaussian Lloyd-Max 3-bit quantization (levels $q \in \{0,\dots,7\}$ mapped to $\mathcal{N}(0, 1)$ centroids $c_q \in \{\pm 0.2451, \pm 0.7560, \pm 1.3439, \pm 2.1520\}$, 10 codes packed per `uint32_t` for single-cycle `v_bfe_u32` extraction on `gfx906`):
- **Keys (per-channel over the 64-token page)**: for each channel $j \in [0, d)$, Welford's online pass computes the exact per-page pre-RoPE mean $\mu_{c,j}$ and standard deviation $\sigma_{c,j}$ (removing static pre-RoPE carrier DC bias without catastrophic cancellation):
  $$q^{(K)}_{t,j} = \operatorname{LM3}\!\left(\frac{k^{\text{pre}}_{t,j} - \mu_{c,j}}{\sigma_{c,j}}\right), \qquad \hat{k}^{\text{pre}}_{t,j} = \mu_{c,j} + c_{q^{(K)}_{t,j}} \, \sigma_{c,j}$$
  Metadata $\mu_{c,j}, \sigma_{c,j}$ are stored in FP16 (`2 * d * 2` bytes per page per KV head). On decode or materialization, keys are dequantized and rotated forward by $+t\theta_i$ on the fly.
- **Values (per-token over 32-element dimension groups)**: for each token $t$ and group $g \in [0, d/32)$, each 32-channel group is mean-centered ($\mu^{(V)}_{t,g}, \sigma^{(V)}_{t,g}$), quantized onto $\operatorname{LM3}$, and given a 1-step closed-form LSQ optimal scale $\alpha^{(V)}_{t,g}$:
  $$q^{(V)}_{t,j} = \operatorname{LM3}\!\left(\frac{v_{t,j} - \mu^{(V)}_{t,g}}{\sigma^{(V)}_{t,g}}\right), \qquad \alpha^{(V)}_{t,g} = \frac{\sum_{j \in g} (v_{t,j} - \mu^{(V)}_{t,g})\, c_{q^{(V)}_{t,j}}}{\sum_{j \in g} c_{q^{(V)}_{t,j}}^2}, \qquad \hat{v}_{t,j} = \mu^{(V)}_{t,g} + c_{q^{(V)}_{t,j}} \, \alpha^{(V)}_{t,g}$$
  Metadata $\mu^{(V)}_{t,g}, \alpha^{(V)}_{t,g}$ are stored in FP16 (`4` bytes per 32-element group per token).

### 1.3 RoPE-Invariant Subspace ($M_{\text{IR}}$) Centered INT8 Radar
For models without a native sparse indexer (`skip_radar = false`), each cold page is indexed by 4 sub-block centroids ($16$ tokens per sub-block) restricted to the **RoPE-invariant (low-frequency / infrared) subspace** $M_{\text{IR}}$:
$$I = \left\{\, i < \frac{d_r}{2} \;\middle|\; \theta_i (B - 1) < \frac{\pi}{2} \,\right\}, \qquad M_{\text{IR}} = I \cup \left(I + \frac{d_r}{2}\right) \cup [d_r, d)$$
High-frequency (UV) rotary channels whose phase wraps by $\ge \pi/2$ within a single 64-token page are masked to zero so sub-block averaging does not suffer destructive phase cancellation.

For each 16-token sub-block $s \in \{0,1,2,3\}$ of page $c$, the masked pre-RoPE keys $x_t = k^{\text{pre}}_t \odot \mathbf{1}_{M_{\text{IR}}}$ are summarized by a direction-mean times norm-mean centroid, centered against a running per-head baseline $\mu_h$ (initialized from the first cold page by `k_fold_v4_init_mu`), and symmetrically quantized to `int8`:
$$c^{\text{raw}}_{c,s} = \left(\frac{1}{16}\sum_{r=0}^{15} \frac{x_r}{\|x_r\|_2}\right) \cdot \left(\frac{1}{16}\sum_{r=0}^{15} \|x_r\|_2\right), \qquad \tilde{c}_{c,s} = (c^{\text{raw}}_{c,s} - \mu_h) \odot \mathbf{1}_{M_{\text{IR}}}$$
$$q^{(C)}_{c,s} = \text{clamp}\!\left(\left\lfloor \frac{\tilde{c}_{c,s}}{s_{c,s}} \right\rceil, -127, 127\right), \qquad s_{c,s} = \frac{\max(\|\tilde{c}_{c,s}\|_\infty,\; 10^{-6})}{127}$$

At decode time (`k_fold_v4_prep_q` + `k_fold_v4_score_pages`), the current query is inverse-rotated to pre-RoPE space, masked by $\mathbf{1}_{M_{\text{IR}}}$, quantized to `int8`, and scored against all $4M$ sub-blocks using `gfx906` 4-way INT8 dot-product instructions (`v_dot4_i32_i8`). Each page's score for KV head $h$ is the maximum across its $G = H_q / H_{\text{kv}}$ GQA query heads and 4 sub-blocks:
$$S_{h,c} = \max_{g \in [0, G)} \max_{s \in \{0,1,2,3\}} \left( s^{(q)}_{h,g} \, s_{c,s} \sum_{j=0}^{d-1} q^{(Q,\text{IR})}_{h,g,j} \, q^{(C)}_{h,c,s,j} \right)$$

### 1.4 Z-Scored Participation-Ratio Adaptive Page Selection
`k_fold_v4_select_pages` computes the mean $\bar{S}_h$ and standard deviation $\sigma_h$ of $\{S_{h,c}\}_{c=0}^{M-1}$, selects the exact top-$K$ pages ($K = \min(M, k_{\max})$, default $k_{\min}=8, k_{\max}=16$), and converts them to z-scores $z_r = (S_{h, c_r} - \bar{S}_h) / \max(\sigma_h, 10^{-6})$.

From the temperature-scaled softmax distribution over the top-$K$ z-scores ($\tau = 0.7$, $\gamma = 1.5$):
$$p_r = \frac{\exp((z_r - z_0)/\tau)}{\sum_{j=0}^{K-1} \exp((z_j - z_0)/\tau)}, \qquad \text{PR} = \frac{1}{\sum_{r=0}^{K-1} p_r^2}, \qquad k_{\text{eff}} = \text{clamp}\!\left(\lceil \gamma \cdot \text{PR} \rceil,\; \min(k_{\min}, K),\; K\right)$$
Sharp, needle-like retrieval produces low $\text{PR}$ (selecting closer to $k_{\min}$ pages); diffuse multi-fact attention produces higher $\text{PR}$ (expanding up to $k_{\max}$ pages). The selected $k_{\text{eff}}$ page indices are sorted ascending for L2 cache locality.

### 1.5 GQA-Shared Split-K Wave64 FlashDecode & Zero-Drop Value Moment Residual
`k_fold_v4_decode_split` processes all hot splits (sinks + hot tail, reading directly from FP16 ring buffers) and all $k_{\text{eff}}$ selected cold pages (dequantizing Lloyd-Max K/V + forward-RoPE in registers) in parallel across splits, sharing KV loads across all $G$ query heads in the GQA group.

To avoid dropping the $M - k_{\text{eff}}$ unretrieved cold pages to zero on diffuse/dense contexts, `k_fold_v4_residual_split` (4 parallel splits per KV head, enabled by default via `G9_FOLD_RESIDUAL=1`) collapses all pruned pages $c \notin \text{Top-}k_{\text{eff}}$ into online log-sum-exp residual splits using each page's stored pre-RoPE key mean $\mu_c$, diagonal key std $\sigma_c$, and FP16 page value mean $\bar{v}_c$ over the RoPE-invariant subspace $M_{\text{IR}}$:
$$\ell_{g, c} = \log(64) + (q^{\text{pre,scaled}}_{g, \text{IR}})^\top \mu_c + \min\!\left(\frac{\lambda_{\text{var}}}{2} \sum_{j \in M_{\text{IR}}} \left(q^{\text{pre,scaled}}_{g, j} \, \sigma_{c, j}\right)^2,\; 2.0\right)$$
where $\lambda_{\text{var}} = 0.5$ by default (`G9_FOLD_RES_VAR`, set `0` for pure first-order Jensen lower bound). `k_fold_v4_combine` merges hot splits, selected cold splits, and residual splits via online log-sum-exp, optionally adding learned per-head attention sink logits (`d_sink`, used by Flint) and applying the post-attention sigmoid gate (`d_gate`, used by Qwen3.5).

Optional asymmetric `K3 / V2` compression (`G9_FOLD_V2=1`) keeps keys at 8-level Lloyd-Max 3-bit while packing values onto 4-level optimal Gaussian Lloyd-Max 2-bit ($\{\pm 0.4528, \pm 1.5104\}$, 16 codes per `uint32_t`, with 1-step LSQ scale), reducing cold value code memory and HBM traffic by `38.5%`.

### 1.6 Memory Footprint & Exact Crossover Formula
Per 128-dim KV head slice (`words = ceil(128/10) = 13` `uint32_t` words per token for K and V):
- **FP16 baseline**: $2 \times 128 \times 2 = 512\text{ B/tok}$.
- **KIVI-3 archive (`skip_radar = true`)**: $2 \times 13 \times 4 = 104\text{ B/tok}$ codes $+ 2 \times 128 \times 2 / 64 = 8\text{ B/tok}$ K meta $+ 2 \times 4 \times 2 = 16\text{ B/tok}$ V meta $= \mathbf{128\text{ B/tok}}$ ($4.0\times$ asymptotic compression per layer; $r \approx 0.250$).
- **KIVI-3 + $M_{\text{IR}}$ INT8 radar (`skip_radar = false`)**: $+ (4 \times 128 + 4 \times 4 + 4)/64 = 8.3\text{ B/tok} \Rightarrow \mathbf{136.3\text{ B/tok}}$ ($r \approx 0.266$).

Across $L$ folded attention layers at context length $C$, Fold-KV allocates:
$$\text{VRAM}_{\text{fold}}(C) \approx L \cdot \min(C, 1028) \cdot b_{\text{f16}} + C \cdot b_{\text{f16}} + L \cdot C \cdot r \cdot b_{\text{f16}} + \text{fixed\_scratch}$$
where the first term is the per-layer FP16 hot ring (`1028` rows), the second term is the single shared linear FP16 prefill/gather scratch layer, and the third term is the compressed archive. Compared against a fallback format costing $b_{\text{fb}} = f \cdot b_{\text{f16}}$ per token per layer ($f=1.0$ for `f16`, $f \approx 0.53$ for `q8_0`, $f \approx 0.27$ for `tq4`), Fold-KV uses less VRAM once:
$$C > C^* \approx \frac{1028\, L}{L(f - r) - 1}$$
For `f16` fallback ($f=1.0$), $C^*$ is roughly **1,800 tokens** on Qwen3.8-27B ($L=16$), **1,850 tokens** on NemoChonk ($L=8$, `skip_radar=true`), **2,100 tokens** on Glimmer/Flint, and **2,200 tokens** on Cascade-3 ($L=6$). Against `q8_0` fallback ($f \approx 0.53$), $C^*$ rises to ~5,000–6,000 tokens.

---

## 2. Code Implementation Architecture

### 2.1 Core Files
| File | Responsibility |
| :--- | :--- |
| `src/kernels/fold_kv.cuh` | Constants (`FOLD_CHUNK_SIZE=64`, `FOLD_HOT_RING_CAP=1028`, `FOLD_MAX_D=256`, `FOLD_MAX_G=16`, `FOLD_MAX_K=32`), `fold_hot_slot`, `fold_kivi3_words`, `gfx906` intrinsics (`v_bfe_u32`, `v_dot4_i32_i8`, Wave64 DPP/swizzle reductions). |
| `src/kernels/fold_kv.h` | `FoldKvCache` host class (`init`, `reset`, `ingest`, `materialize_prefill`, `ingest_prefill`, `gather_kv`, `indexed_mqa_decode`, `decode_attn`), `FoldKvLayout` strided layout descriptor, and pure-host auto-routing estimators (`fold_kv_estimate_bytes`, `fold_kv_should_enable`, `fold_kv_resolve_fallback`). |
| `src/kernels/fold_kv.hip` | All 13 HIP kernels (`k_fold_v4_init_mu`, `k_fold_v4_pack_batch`, `k_fold_v4_unpack_cold`, `k_fold_v4_copy_hot_to_lin`, `k_fold_v4_copy_lin_to_hot`, `k_fold_v4_gather_kv`, `k_fold_v4_indexed_mqa_tiles`, `k_fold_v4_prep_q`, `k_fold_v4_score_pages`, `k_fold_v4_select_pages`, `k_fold_v4_decode_split`, `k_fold_v4_residual_split`, `k_fold_v4_combine`). |
| `src/core/fit.h`, `src/core/fit.cpp` | `fold_kv_enabled(kv_type)` flag detection and Fold-KV-aware VRAM fit plans (`fit_qwen_est`, `fit_flint`, `fit_glimmer_est`). |
| `tools/g9-gen.cpp`, `tools/g9-kld.cpp`, `tools/g9-server.cpp` | `--kv fold`, `--fold-kv`, and `--fallback-kv <mode>` CLI parsing. |

### 2.2 Strided Layout & Prefill / Decode Lifecycle
Backends store KV caches in different memory layouts (token-major `[T, Hkv, d]`, head-major `[Hkv, T, d]`, or interleaved `[T, 2, Hkv, d]`). `FoldKvLayout{row_stride, head_stride}` decouples all kernels from backend buffer layout without extra transposes:
1. **Prefill (`nt > 1`)**:
   - If `pbase > 0`, `materialize_prefill` reconstructs `[0 .. pbase-1]` from KIVI-3 + hot ring into the single shared 1-layer FP16 scratch buffer (`fold_pf_k_`, `fold_pf_v_`).
   - The backend's native FP16 prefill attention kernel runs at full speed on the linear scratch buffer.
   - `ingest_prefill` packs any newly aged-out 64-token pages into KIVI-3 (+ radar) and updates the compact FP16 hot ring.
2. **Decode (`nt == 1`)**:
   - Backend writes the new token directly to `slot = fold_hot_slot(n_past, FOLD_HOT_SINK_CAP)` in its per-layer FP16 hot ring.
   - `ingest` packs any page that just crossed the hot window boundary.
   - **Radar path** (Qwen3.5, Glimmer, Flint, Cascade-3): `decode_attn` runs `prep_q -> score_pages -> select_pages -> decode_split (+ residual_split) -> combine` (with optional `G9_FOLD_STRIDE > 1` periodic page-selection reuse when `M` is unchanged). When `M == 0` or `M <= k_min` (short context where all history still fits inside the 1,028-row hot ring), `decode_attn` returns `false` and the backend runs its native dense FP16 FlashDecode directly on the hot ring.
   - **Native-indexer path** (NemoChonk, `skip_radar = true`): NemoChonk's own sparse indexer selects top-$k$ token positions, and `indexed_mqa_decode` (`k_fold_v4_indexed_mqa_tiles`) fuses hot-ring FP16 reads and cold-archive Lloyd-Max K/V dequantization directly into NemoChonk's `attention_partials` tiles (`[heads, tiles, d+2]`) consumed by `merge_attention`, eliminating the per-layer `gather_kv -> FP16 scratch` round-trip during decode.

### 2.3 Backend Integration Matrix
| Backend | Source Files | Folded Layers | Layout (`row_stride`, `head_stride`) | Radar | Native Fallback Modes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5 / Qwen3.8** | `src/models/qwen3.8-27b/qwen35.hip` | Full attention layers (`!is_recr`, trunk) | Token-major `(Hkv*d, d)` | Enabled (`d=256`, partial RoPE `rope_dims=64`) | `f16`, `q8_0`, `tq4` (`hd=256, gqa<=8`) |
| **Muse Glimmer 1.5** | `src/models/muse-glimmer/glimmer.hip` | Global NoPE layers (`!is_swa`) | Token-major `(Hkv*d, d)` | Enabled (`d=128`, NoPE `rope_dims=0`) | `f16`, `q8_0`, `f16-q8_0` |
| **Flint** | `src/models/flint/flint.hip` | Full NoPE layers (`!swa && !rope`) | Head-major `(d, rows*d)` | Enabled (`d=128/256`, NoPE, learned `d_sink`) | `f16` |
| **Nemotron-Cascade-3** | `src/models/nemotron-cascade3/cascade.hip` | 6 NoPE attention layers (`Hkv=2, G=16`) | Interleaved `(512, 128)` | Enabled (`d=128`, NoPE) | `f16` |
| **NemoChonk** | `src/models/nemochonk/nemochonk.hip` | 8 indexed MQA layers (`d=256` split as `2 x 128`) | Token-major `(d, 128)` | Disabled (`skip_radar=true`, fused `indexed_mqa_decode`) | `f16` |

---

## 3. Auto-Routing & Fallback Approach

Passing `--kv fold` (or `--fold-kv` / `G9_KV=fold` / `G9_FOLD_KV=1`) always routes to the **most memory-conservative KV representation** for the target context length:

1. **Default fallback is `f16`**.
2. **Optional user override**: `--fallback-kv <f16|q8_0|tq4|f16-q8_0>` (or `G9_FOLD_FALLBACK_KV=<mode>`) lets the user choose a different fallback format when supported by the loaded model. If the requested fallback is unsupported by that backend (for example `--fallback-kv q8_0` on NemoChonk, Cascade-3, or Flint, or `--fallback-kv tq4` on Glimmer), Ruby logs a warning and clamps to `f16`.
3. **Exact VRAM comparison**: Each backend calls `fold_kv_should_enable(...)`, comparing `fold_kv_estimate_bytes(...)` against `n_folded * max_ctx * fold_kv_fallback_bytes_per_tok(...)`.
   - If `max_ctx <= 1028` or `fold_bytes >= fallback_bytes`, the backend routes transparently to the fallback mode (restoring full native behavior including HIP decode graphs and multi-slot support where available) and prints:
     ```text
     <backend>: --kv fold auto-routed to <fb> at ctx=<C> (fold <X> MB >= <fb> <Y> MB; set G9_FOLD_FORCE=1 to force)
     ```
   - If `fold_bytes < fallback_bytes`, Fold-KV v4.1 activates.
4. **Forced override**: Setting `G9_FOLD_FORCE=1` bypasses the crossover gate and forces Fold-KV even at short context. `g9-kld` automatically sets `G9_FOLD_FORCE=1` (without overwriting an explicit `G9_FOLD_FORCE=0`) when `--kv fold` is passed so short-chunk (`c=512` / `c=1024`) KLD tests still exercise the Fold-KV kernels.

### Environment & CLI Knobs
| Flag / Env Var | Default | Effect |
| :--- | :--- | :--- |
| `--kv fold` / `--fold-kv` / `G9_FOLD_KV=1` | off | Enable memory-conservative Fold-KV routing. |
| `--fallback-kv <mode>` / `G9_FOLD_FALLBACK_KV` | `f16` | Fallback KV mode when Fold-KV is not smaller (`f16`, `q8_0`, `tq4`, `f16-q8_0`). |
| `G9_FOLD_FORCE=1` | `0` (`1` in `g9-kld`) | Force Fold-KV even below the VRAM crossover point. |
| `G9_FOLD_KMIN` / `G9_FOLD_KMAX` | `8` / `16` | Adaptive unfolded cold-page bounds per KV head (max `32`). |
| `G9_FOLD_PR_TAU` | `0.7` | Softmax temperature on top-$K$ z-scores for Participation Ratio. |
| `G9_FOLD_RESIDUAL` | `0` | Opt-in zero-drop value moment residual over pruned cold pages (`1` to enable for diffuse/summarization workloads). |
| `G9_FOLD_RES_VAR` | `0.0` | Optional second-order diagonal key variance weight $\lambda_{\text{var}} \in [0, 1]$ in residual logits (`0.0` default = first-order Jensen lower bound). |
| `G9_FOLD_V2` | `0` | Asymmetric `K3 / V2` mode: 4-level Gaussian Lloyd-Max 2-bit values (`16` codes/`uint32_t`). |
| `G9_FOLD_H32` | `1` | Normalized order-32 Sylvester–Hadamard (`H32`) block rotation before 3-bit Lloyd-Max quantization on all `V` dims and NoPE `K` dims (`[align32(rope_dims), d)`). |
| `G9_FOLD_SPREAD` | `1` | Log-normal within-sub-block variance spread bonus ($+\sigma_{hj}^2/2$, capped at `4.0` logits) in `score_pages` to surface diluted needle sub-blocks. |
| `G9_FOLD_HT_TAIL` | `0` | Opt-in exact systematic PPS Horvitz–Thompson tail survey (`0..8` extra cold pages per step with logit shift $\delta_j = -\log \pi_j$, Philox4x32-10). |
| `G9_FOLD_STRIDE` | `1` | Periodic cold-page radar stride (`1..16`); when `> 1` and `M` is unchanged, reuses `d_sel_pages` across steps to amortize scoring/selection. |

---

## 4. Observed Measurements (AMD Instinct MI50 32 GB, `gfx906`)

All 5 backends below include **Fold-KV v4.4** (`9ea009d`, `h32=1, spread=1, ht=0, res=0`) 32K-capped validation runs alongside the **v4.3** (`eaa0128` / `6c9d9e0`) 64K/128K baselines.

### 4.1 Qwen3.8-27B-UD-IQ3_XXS (`9ea009d` CI `52678698954`; `v4.3` `52669019115`; 128K `52635172806`)
16 folded full-attention layers (`H=24, Hkv=4, d=256, rope_dims=64`, `h32_k_start=64`):

| Context | Mode | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2.5K** (`1,891` prompt tok) | `--kv f16` | `12.9 GB` | `329.8` | `38.6` | `2/2` (`121, 219`) |
| **2.5K** (`1,891` prompt tok) | `--kv fold` (`v4.4`) | `12.9 GB` | `315.2` | `36.0` (`-6.7%`) | **`2/2` exact** (`121, 219`) |
| **16K** (`14,982` prompt tok) | `--kv f16` | `13.8 GB` | `311.9` | `36.3` | `2/2` (`317, 96...`) |
| **16K** (`14,982` prompt tok) | `--kv fold` (`v4.4`) | **`13.3 GB` (`-0.5 GB`)** | `296.8` | `35.4` (`-2.5%`) | **`2/2` verbatim** (`317, 96...`) |
| **32K** (`30,368` prompt tok) | `--kv f16` | `14.9 GB` | `260.2` | `34.8` | `1/2` (64-tok cap) |
| **32K** (`30,368` prompt tok) | `--kv fold` (`v4.4`) | **`13.7 GB` (`-1.2 GB`)** | `248.6` | **`35.0` (`+0.6%`)** | **`2/2` exact** (`534, 1850`) |
| **64K** | `--kv f16` | baseline | — | `31.6` | exact (`975`) |
| **64K** | `--kv fold` (`v4.3`) | **`-2.5 GB`** | — | **`34.2` (`+8.2%`)** | exact (`975`) |
| **128K** (`123,200` prompt tok) | `--kv f16` | `21.3 GB` | `120.9` | `26.5` | `2/2` (`1857, 7128`) |
| **128K** (`123,200` prompt tok) | `--kv fold` (`5ed011f`) | **`15.9 GB` (`-5.4 GB`)** | `117.3` | **`32.2` (`+21.5%`)** | `1/2` (`1850` vs `1857`, `7128` exact) |

**`g9-kld` quality gate (`9ea009d`, `c=1024`, 2 chunks, `cold_pages=9` active)**:
`--kv f16`: Mean KLD `0.000320`, Same Top-p `99.217%`, PPL `5.4274` (base `5.4238`).
`--kv fold` (`v4.4`): **PASS** — Mean KLD **`0.001693`** (`-48.8%` vs `v4.3` `0.003309`), Median `0.000305`, Same Top-p **`98.826%`**, PPL **`5.4383`**.

### 4.2 NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS (`9ea009d` CI `52678699792`; `v4.3` `52666129926`; 64K/128K `52649671641`)
8 folded indexed MQA layers (`d=256` packed as `2 x 128`, `skip_radar=true`, fused `indexed_mqa_decode`, `h32=1`, `cache_per_token`: `10,244 B/tok` $\to$ `4,868 B/tok`, `2.10x` reduction including uncompressed FP16 indexer keys):

| Context | Mode | Free VRAM After Load | Prefill (tok/s) | Decode (tok/s) | Needle / Output Parity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2.5K** (`1,785` prompt tok) | `--kv f16` | `7.15 GiB` | `288.6` | `67.80` | baseline |
| **2.5K** (`1,785` prompt tok) | `--kv fold` (`v4.4` fused) | `7.15 GiB` | `283.7` | `62.62` (`-7.6%`) | verbatim match |
| **16K** (`13,787` prompt tok) | `--kv f16` | `7.02 GiB` | `215.7` | `21.72` | `0/2` |
| **16K** (`13,787` prompt tok) | `--kv fold` (`v4.4` fused) | **`7.08 GiB` (`+65.0 MB`)** | **`217.4`** | **`23.55` (`+8.4%`)** | **`2/2` exact** (`317, 968`) |
| **32K** (`27,760` prompt tok) | `--kv f16` | `6.86 GiB` | `185.8` | `14.28` | `0/2` |
| **32K** (`27,760` prompt tok) | `--kv fold` (`v4.4` fused) | **`6.99 GiB` (`+138.4 MB`)** | **`187.8`** | **`14.87` (`+4.1%`)** | **`2/2` exact** (`534, 1850`) |
| **64K** (`55,706` prompt tok) | `--kv f16` | `6.55 GiB` | `147.8` | `8.36` | baseline |
| **64K** (`55,706` prompt tok) | `--kv fold` (`22b7193`) | **`6.82 GiB` (`+285.2 MB`)** | **`150.1` (`+1.6%`)** | **`8.91` (`+6.6%`)** | exact match (`ID-0125`) |
| **128K** (`112,112` prompt tok) | `--kv f16` | `5.93 GiB` | `105.4` | `4.56` | baseline |
| **128K** (`112,112` prompt tok) | `--kv fold` (`22b7193`) | **`6.47 GiB` (`+589.3 MB`)** | **`107.1` (`+1.6%`)** | **`4.82` (`+5.6%`)** | exact match (`ID-0251`) |

**`g9-kld` quality gate (`9ea009d`, `c=1024`, 2 chunks, `cold_pages=1` active)**:
`--kv f16`: Mean KLD `0.001424`, Same Top-p `97.358%`, PPL `6.0163` (base `6.0131`).
`--kv fold` (`v4.4`): **PASS** — Mean KLD **`0.003477`** (vs `0.005956` at `c=512` on `v4.3`), Median `0.001583`, Same Top-p **`96.869%`**, PPL **`6.0197`**.

### 4.3 Muse-Glimmer-1.5-30B-UD-IQ2_XXS (`9ea009d` CI `52681483938`; `v4.3` `52669027388`; 128K `52656780923`)
13 folded global NoPE layers (`H=32, Hkv=2, G=16, d=128`, `rope_dims=0`; `13 KiB/tok` $\to$ `5 KiB/tok`, expanding max fitted context from `1.5M` to `4.0M`):

| Context | Mode | VRAM In Use | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2.5K** (`1,645` prompt tok) | `--kv f16` | `12.0 GB` | `313.4` | `35.1` | `2/2` (`121, 219`) |
| **2.5K** (`1,645` prompt tok) | `--kv fold` (`v4.4`) | `12.0 GB` (`14.3 + 2.5 MB`) | `303.3` | `34.1` (`-2.8%`) | **`2/2` exact** (`121, 219`) |
| **16K** (`12,695` prompt tok) | `--kv f16` | `12.2 GB` | `304.8` | `33.6` | `2/2` (`317, 968`) |
| **16K** (`12,695` prompt tok) | `--kv fold` (`v4.4`) | **`12.1 GB` (`-0.1 GB`)** | `294.1` | **`33.7` (`+0.3%`)** | **`2/2` verbatim** (`317, 968`, up from `1/2` in `v4.3`) |
| **32K** (`25,569` prompt tok) | `--kv f16` | `12.4 GB` | `288.1` | `32.6` | `2/2` (`534, 1850`) |
| **32K** (`25,569` prompt tok) | `--kv fold` (`v4.4`) | **`12.2 GB` (`-0.2 GB`)** | `277.2` | **`33.5` (`+2.8%`)** | **`2/2` verbatim** (`534, 1850`) |
| **64K** (`51,317` prompt tok) | `--kv f16` | `12.9 GB` | `255.0` | `29.9` | `2/2` (`975, 3607`) |
| **64K** (`51,317` prompt tok) | `--kv fold` (`v4.3`) | **`12.4 GB` (`-0.5 GB`)** | `247.4` | **`33.5` (`+12.0%`)** | **`2/2` exact** (`975, 3607`) |
| **128K** (`103,327` prompt tok) | `--kv f16` | `13.7 GB` | `211.6` | `26.5` | `2/2` (`1857, 7128`) |
| **128K** (`103,327` prompt tok) | `--kv fold` (`22b7193`) | **`12.7 GB` (`-1.0 GB`)** | `206.0` | **`31.0` (`+17.0%`)** | **`2/2` exact** (`1857, 7128`) |

**`g9-kld` quality gate (`9ea009d`, `c=1024`, 2 chunks, `cold_pages=9` active)**:
`--kv f16`: Mean KLD `0.000479`, Same Top-p `99.315%`, PPL `5.8412` (base `5.8380`).
`--kv fold` (`v4.4`): **PASS** — Mean KLD **`0.002070`**, Median `0.000363`, Same Top-p **`98.532%`**, PPL **`5.8277`** (`34.7 tok/s` vs `34.5 tok/s` `f16`).

### 4.4 Flint v1.1 (`flint-v1.1-UD-Q4_K_XL`, `9ea009d` CI `52676479370`; `v4.3` 64K `52672356465`)
14 folded full NoPE layers + 35 window layers (`H=32, Hkv=4, G=8, d=128`, `rope_dims=0`, learned `d_sink`):

| Context | Mode | KV Cache (Total VRAM) | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2.5K** (`1,664` prompt tok) | `--kv f16` | `0.18 GB` (`25.6 GB`) | `1536.0` | `110.1` | `2/2` (`121, 219`) |
| **2.5K** (`1,664` prompt tok) | `--kv fold` (`v4.4`) | `0.17 GB` (`25.5 GB`) | `1267.8` | `106.4` (`-3.4%`) | **`2/2` exact** (`121, 219`, up from `0/2` in `v4.3`) |
| **16K** (`12,850` prompt tok) | `--kv f16` | `0.58 GB` (`25.9 GB`) | `1878.4` | `100.4` | `2/2` (`317, 968`) |
| **16K** (`12,850` prompt tok) | `--kv fold` (`v4.4`) | **`0.31 GB`** (`25.7 GB`) | `1784.4` | **`107.8` (`+7.4%`)** | `0/2` |
| **32K** (`25,881` prompt tok) | `--kv f16` | `1.05 GB` (`26.4 GB`) | `1555.0` | `89.7` | `2/2` (`534, 1850`) |
| **32K** (`25,881` prompt tok) | `--kv fold` (`v4.4`) | **`0.46 GB`** (`25.9 GB`) | `1493.6` | **`106.4` (`+18.6%`)** | `1/2` (`1850`, `499` vs `534`) |
| **64K** (`51,943` prompt tok) | `--kv f16` | `1.99 GB` (`27.3 GB`) | `1134.3` | `74.0` | `1/2` (`975`, `3635` vs `3607`) |
| **64K** (`51,943` prompt tok) | `--kv fold` (`v4.3`) | **`0.78 GB`** (`26.3 GB`, `-1.0 GB`) | `1086.3` | **`102.7` (`+38.8%`)** | **`2/2` exact** (`975, 3607`) |

### 4.5 Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL (`9ea009d` CI `52676469700`; `v4.3` 64K `52673207467`)
6 folded NoPE attention layers (`H=32, Hkv=2, G=16, d=128`, `rope_dims=0`; `f16 KV 6 KiB/tok`):

| Context | Mode | VRAM In Use (KV / Archive) | TTFT (s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **4K** (`1,889` prompt tok) | `--kv f16` | `18.4 GB` (`25.2 MB`) | `2.36` | `133.6` | `2/2` (`121, 219`) |
| **4K** (`1,889` prompt tok) | `--kv fold` (`v4.4`) | `18.4 GB` (`9.0 + 4.0 MB`) | `2.44` | `132.2` (`-1.0%`) | **`2/2` exact** (`121, 219`) |
| **16K** (`14,980` prompt tok) | `--kv f16` | `18.5 GB` (`101 MB`) | `31.14` | `67.9` | `0/2` (`191, 408`) |
| **16K** (`14,980` prompt tok) | `--kv fold` (`v4.4`) | **`18.4 GB`** (`28.2 + 16.0 MB`) | `32.79` | **`132.4` (`+95.0%` / `1.95x`)** | `0/2` (verbatim `f16`) |
| **32K** (`30,366` prompt tok) | `--kv f16` | `18.6 GB` (`201 MB`) | `94.29` | `42.9` | `1/2` (`534, 1500`) |
| **32K** (`30,366` prompt tok) | `--kv fold` (`v4.4`) | **`18.5 GB`** (`53.8 + 32.0 MB`) | `99.36` | **`132.2` (`+208.2%` / `3.08x`)** | `1/2` (verbatim `f16`) |
| **64K** (`61,140` prompt tok) | `--kv f16` | `18.8 GB` (`403 MB`) | `327.35` | `24.4` | `2/2` (`975, 3607`) |
| **64K** (`61,140` prompt tok) | `--kv fold` (`v4.3`) | **`18.6 GB`** (`104.8 + 64.0 MB`) | `332.51` | **`132.6` (`+444.0%` / `5.44x`)** | `1/2` (`975`, `982` vs `3607`) |

**`g9-kld` quality check (`9ea009d`, `c=1024`, 2 chunks, `cold_pages=9` active)**:
`--kv f16`: Mean KLD `0.009916`, Same Top-p `96.184%`, PPL `7.6891` (vs base `7.7497`).
`--kv fold` (`v4.4`): Mean KLD **`0.022800`** (`-27.1%` vs `v4.3` `0.031274`), Median `0.007352`, Same Top-p **`95.303%`** (`+1.37 pp`), PPL **`7.6093`**.

---

## 5. Caveats, Drawbacks, and Bottlenecks

### 5.1 Caveats & Feature Constraints
- **Single-slot only when Fold-KV is active**: Fold-KV currently supports `--slots 1` on Glimmer, Flint, Cascade-3, and NemoChonk (on Qwen3.5, `o.reader` is excluded). Multi-slot serving should use `--kv q8_0` or `--kv tq4`.
- **HIP decode graphs disabled when Fold-KV is active**: Dynamic `k_eff` page selection and per-step ring/pack transitions disable `DGraphs` on Glimmer and NemoChonk while Fold-KV is active (graphs remain enabled whenever auto-routing falls back to `f16` / `q8_0`).
- **MTP / speculative decoding**: Disabled with `--kv fold` on NemoChonk (`--mtp-file none` required when Fold-KV is active).
- **Qwen4 excluded**: Qwen4 already uses its own QSA pooled indexer and optional host-RAM KV (`--kv-host`), so `--kv fold` does not activate on `c.qwen4`.
- **Short-context `M <= k_min` behavior**: While `n_kv <= 1028`, all tokens remain in the FP16 hot ring. Even with `G9_FOLD_FORCE=1`, radar-based backends fall back to native dense FP16 decode until enough cold pages exist.

### 5.2 Quality Drawbacks
- **3-bit quantization noise & rare digit slips at extreme length**: KIVI-3 is lossy. At 128K on Qwen3.8-27B, 1 of 2 buried 4-digit needles drifted by one digit (`1850` vs `1857`) while the second was exact (`7128`). On NemoChonk (which uses its native FP16 sparse indexer for retrieval and KIVI-3 only for payload storage), 32K needle recall was `2/2` exact and `c=512` KLD delta was `+0.00084`.
- **Uncompressed indexer overhead on NemoChonk**: NemoChonk keeps its FP16 sparse-indexer keys (`index_dim`) uncompressed alongside KIVI-3 KV, capping whole-cache compression to `~2.1x` rather than the `~3.8–4.0x` achieved on pure-attention KV layers.

### 5.3 Performance & Memory Bottlenecks
- **Shared 1-layer FP16 prefill scratch**: Multi-token prefill materializes the full `[0..pbase-1]` history into one linear FP16 scratch buffer (`fold_pf_k_`, `fold_pf_v_`) per layer pass. This keeps prefill attention at full FP16 speed, but:
  1. Adds $1 \times C \cdot b_{\text{f16}}$ VRAM overhead (creating the short-context crossover $C^*$, which auto-routing mitigates).
  2. Adds an unpack + re-pack pass during multi-chunk prefill, causing a minor `~2–3%` prefill throughput drop at 128K on Qwen3.8-27B (`120.9 -> 117.3 tok/s`).
- **Linear $O(M)$ radar scan on decode**: `k_fold_v4_score_pages` scans all $4M$ `int8` sub-block centroids per decode step. With `v_dot4_i32_i8` this is negligible through 128K (`M = 2048` pages), where reduced HBM KV bandwidth yields `+15%` to `+22%` faster decode than FP16, but at extreme contexts ($\ge 512\text{K}$) a hierarchical or IVF index would be needed to keep scoring sub-linear.
- **Per-head `d <= 256` kernel limit**: `FOLD_MAX_D = 256` is fixed by shared-memory staging (`s_row`, `s_q3`). Models with wider heads (like NemoChonk's `d = 512`) work around this by slicing each head into `d / 128` virtual 128-dim heads with `skip_radar = true`.

---

## 6. Attributions

Only mathematical formulations and architectural concepts actually used in this implementation are attributed below:

- **Coherence LLM (`project-89/coherence-llm`) & Coherence Lattice (`project-89/coherence-lattice`)** — [github.com/project-89/coherence-llm](https://github.com/project-89/coherence-llm), [github.com/project-89/coherence-lattice](https://github.com/project-89/coherence-lattice):
  - Reversible hot/cold virtual-memory KV cache split (flat on-accelerator FP16 hot window paired with a 3-bit KIVI cold archive that unfolds top-$k$ pages on demand).
  - Pre-RoPE RoPE-invariant subspace ($M_{\text{IR}}$) frequency cutoff ($\theta_i (B - 1) < \pi/2$) and centered pre-RoPE $M_{\text{IR}}$ centroid radar for cold-page retrieval.
  - Participation Ratio ($\text{PR} = 1 / \sum_r p_r^2$) applied to top-$K$ page scores to determine the adaptive unfolded page budget $k_{\text{eff}}$.
- **Flat Inference v7.1** — S. Fourdrinier, *"Flat Inference: Breaking Out of the Box"* ([github.com/sfourdrinier/flat-inference](https://github.com/sfourdrinier/flat-inference), Dec 2026):
  - Order-32 normalized Sylvester–Hadamard (`H32`) block rotation prior to low-bit KV quantization (rotating `q` once per head and inverse-rotating the accumulated value output once), log-normal within-page spread bonus ($m_{hj} + \sigma_{hj}^2 / 2$) in radar page scoring, and systematic PPS Horvitz–Thompson tail sampling with logit shift $\delta_j = -\log \pi_j$ via Philox4x32-10.
- **HorizonKV** — A. Hart, *"HorizonKV Technical Report"* ([github.com/ashhart/HKV](https://github.com/ashhart/HKV)):
  - Zero-Drop Value Moment Residual collapsing pruned cold blocks into virtual log-sum-exp residual splits merged in Split-K combine, anchored on the RoPE-invariant content subspace.
- **RetrievalAttention / RetroInferV2** — Microsoft Research ([github.com/microsoft/RetrievalAttention](https://github.com/microsoft/RetrievalAttention)):
  - Second-order diagonal key variance correction ($\frac{1}{2} q^\top \operatorname{diag}(\sigma_c^2) q$) for pruned cluster/page attention estimation, and fused sparse-attention dequantization without intermediate KV gather buffers.
- **StrideKV** — iPPLab ([github.com/iPPLab/StrideKV](https://github.com/iPPLab/StrideKV)):
  - Periodic retrieval-stride reuse (`G9_FOLD_STRIDE`), amortizing cold-page scoring and selection across consecutive decode steps while the cold page count $M$ is unchanged.
- **PhaseAttn v3.0** — J. Jackson, *"PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing & Spherical Lattice KV Compression for Native 1M-Context LLMs"* ([github.com/jacksonjp0311-gif/phase-attn](https://github.com/jacksonjp0311-gif/phase-attn)):
  - Pre-RoPE carrier mean subtraction prior to quantization, zero-shared-memory 8-level (`phase_q3`) / 4-level (`phase_q2`) optimal Gaussian Lloyd-Max quantization with LSQ scale refinement, and asymmetric key-dominant rate allocation ($R_K > R_V$).
- **Lloyd-Max Scalar Quantization** — J. Max, *"Quantizing for Minimum Distortion"* (IRE Trans. Inf. Theory, 1960); S. Lloyd (1982):
  - Optimal 8-level $\mathcal{N}(0, 1)$ scalar quantizer centroids and decision thresholds.
- **KIVI** — Z. Liu et al., *"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"* (ICML 2024):
  - Per-channel key quantization across tokens and per-token value quantization across dimension groups, adapted here to 3-bit (`10 x 3-bit` codes per `uint32_t`).
- **StreamingLLM / Attention Sinks** — G. Xiao et al., *"Efficient Streaming Language Models with Attention Sinks"* (ICLR 2024):
  - Permanently retaining the initial $S = 4$ sink tokens in the FP16 hot ring buffer.
- **FlashDecoding** — T. Dao et al., *"Flash-Decoding for Long-Context Inference"* (2023):
  - Split-K parallel attention over KV blocks with online softmax (`m, l, o`) and final log-sum-exp combine reduction.

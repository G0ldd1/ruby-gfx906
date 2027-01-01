# Fold-KV v4.4 (`--kv fold`)

Fold-KV v4.4 is an opt-in, reversible hot/cold KV cache compression runtime for AMD Instinct MI50 (`gfx906` / Wave64). It keeps recent tokens and attention sinks in a compact FP16 ring buffer, compresses aged-out cold pages into a pre-RoPE 3-bit KIVI archive on GPU, and retrieves only the most relevant cold pages per decode step (or feeds an existing model-native sparse indexer).

Default behavior (`--kv f16`) is completely unchanged. When `--kv fold` is passed, Ruby automatically chooses whichever representation uses less VRAM for the requested context length—Fold-KV v4.4 above the memory crossover point, or a configurable fallback KV format (`f16` by default, or `--fallback-kv`) below it.

---

## 1. Mathematical Formulation

### 1.1 Hot / Cold Partitioning
Each folded attention layer splits sequence positions $t \in [0, n_{\text{kv}})$ into:
- **Attention sinks**: $t \in [0, S)$, with $S = 4$, pinned permanently in FP16.
- **Cold pages**: contiguous 64-token pages ($B = 64$, matching one Wave64) indexed by $c \in [0, M)$, covering positions $[S + cB,\; S + (c+1)B)$. A page is packed once at least $W = 4$ hot pages ($W \cdot B = 256$ tokens) follow it, so the number of packed cold pages is:
  $$M = \max\!\left(0,\; \left\lceil \frac{n_{\text{kv}} - S}{B} \right\rceil - W\right)$$
  (first cold page packed at $n_{\text{kv}} = S + W B + 1 = 261$; steady-state hot tail holds between $193$ and $256$ tokens).
- **Hot tail**: the remaining recent tokens $[S + MB,\; n_{\text{kv}})$, kept directly in the FP16 ring buffer (`FOLD_HOT_RING_CAP = S + 1024 = 1028` rows, indexed via `pos < S ? pos : S + ((pos - S) & 1023)`).

### 1.2 Pre-RoPE Inverse Rotation & KIVI-3 Cold Archive
Standard post-RoPE keys rotate with position $t$, which inflates per-channel dynamic range across a 64-token page. Before packing page $c$, `k_fold_v4_pack_batch` applies the exact inverse RoPE rotation on the rotated subspace $[0, d_r)$:
$$\begin{pmatrix} k^{\text{pre}}_{t, i} \\ k^{\text{pre}}_{t, i + d_r/2} \end{pmatrix} = \begin{pmatrix} \cos(t\theta_i) & \sin(t\theta_i) \\ -\sin(t\theta_i) & \cos(t\theta_i) \end{pmatrix} \begin{pmatrix} k^{\text{post}}_{t, i} \\ k^{\text{post}}_{t, i + d_r/2} \end{pmatrix}, \qquad \theta_i = \text{base}^{-2i / d_r}$$
Channels $j \ge d_r$ (including all channels on NoPE layers where $d_r = 0$) pass through unchanged.

Mean-centered 8-level optimal Gaussian Lloyd-Max 3-bit quantization (levels $q \in \{0,\dots,7\}$ mapped to $\mathcal{N}(0, 1)$ centroids $c_q \in \{\pm 0.2451, \pm 0.7560, \pm 1.3439, \pm 2.1520\}$, 10 codes packed per `uint32_t` for single-cycle `v_bfe_u32` extraction on `gfx906`):
- **Keys (per-channel over the 64-token page)**: for each channel $j \in [0, d)$, Welford's online pass computes the exact per-page pre-RoPE mean $\mu_{c,j}$ and standard deviation $\sigma_{c,j}$ (removing static pre-RoPE carrier DC bias without catastrophic cancellation):
  $$q^{(K)}_{t,j} = \operatorname{LM3}\!\left(\frac{k^{\text{pre}}_{t,j} - \mu_{c,j}}{\sigma_{c,j}}\right), \qquad \hat{k}^{\text{pre}}_{t,j} = \mu_{c,j} + c_{q^{(K)}_{t,j}} \, \sigma_{c,j}$$
  Metadata $\mu_{c,j}, \sigma_{c,j}$ are stored in FP16 (`2 * d * 2` bytes per page per KV head). On decode or materialization, keys are dequantized and rotated forward by $+t\theta_i$ on the fly; during decode (`k_fold_v4_decode_split` and `k_fold_v4_indexed_mqa_tiles`), cold dequantized keys also receive **Cold-K Variance Equalization** (`G9_FOLD_COLD_K_GAIN=1.0172`, matching the variance-restoring factor $1 / \sqrt{1 - D_3} \approx 1.0177$ for 3-bit Gaussian Lloyd-Max distortion $D_3 \approx 0.03454$, where $\operatorname{Var}(\hat{x}) = (1 - D_3)\operatorname{Var}(x)$) to compensate for quantization variance shrinkage against exact FP16 hot keys.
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

### 1.4 Stage-1.5 Refinement & Z-Scored Participation-Ratio Adaptive Page Selection
When $M > k_{\max}$ and `G9_FOLD_S15_K > 0` (default `24`), `k_fold_v4_refine_s15` reranks the top $\min(M, \text{s15\_k})$ Stage-1 radar candidates before selection by scanning their exact dequantized 3-bit pre-RoPE $M_{\text{IR}}$ keys across all 64 tokens per page and taking $\max_{t}\!\left(\max(s_t,\; w_{\text{pair}} (s_t + s_{t+1}))\right)$ (with coherent-pair weight `G9_FOLD_S15_PAIR=0.50` by default). This prevents multi-token needles from being diluted by surrounding filler tokens in the 16-token sub-block mean.

`k_fold_v4_select_pages` then computes the mean $\bar{S}_h$ and standard deviation $\sigma_h$ of $\{S_{h,c}\}_{c=0}^{M-1}$, selects the exact top-$K$ pages ($K = \min(M, k_{\max})$, default $k_{\min}=8, k_{\max}=16$), and converts them to z-scores $z_r = (S_{h, c_r} - \bar{S}_h) / \max(\sigma_h, 10^{-6})$.

From the temperature-scaled softmax distribution over the top-$K$ z-scores ($\tau = 0.7$, $\gamma = 1.5$):
$$p_r = \frac{\exp((z_r - z_0)/\tau)}{\sum_{j=0}^{K-1} \exp((z_j - z_0)/\tau)}, \qquad \text{PR} = \frac{1}{\sum_{r=0}^{K-1} p_r^2}, \qquad k_{\text{eff}} = \text{clamp}\!\left(\lceil \gamma \cdot \text{PR} \rceil,\; \min(k_{\min}, K),\; K\right)$$
Sharp, needle-like retrieval produces low $\text{PR}$ (selecting closer to $k_{\min}$ pages); diffuse multi-fact attention produces higher $\text{PR}$ (expanding up to $k_{\max}$ pages). The selected $k_{\text{eff}}$ page indices are sorted ascending for L2 cache locality.

### 1.5 GQA-Shared Split-K Wave64 FlashDecode & Zero-Drop Value Moment Residual
`k_fold_v4_decode_split` processes all hot splits (sinks + hot tail, reading directly from FP16 ring buffers) and all $k_{\text{eff}}$ selected cold pages (dequantizing Lloyd-Max K/V + forward-RoPE in registers) in parallel across splits, sharing KV loads across all $G$ query heads in the GQA group.

To avoid dropping the $M - k_{\text{eff}}$ unretrieved cold pages to zero on diffuse/dense contexts, `k_fold_v4_residual_split` (4 parallel splits per KV head, opt-in via `G9_FOLD_RESIDUAL=1`) collapses all pruned pages $c \notin \text{Top-}k_{\text{eff}}$ into online log-sum-exp residual splits using each page's stored pre-RoPE key mean $\mu_c$, diagonal key std $\sigma_c$, and FP16 page value mean $\bar{v}_c$ over the RoPE-invariant subspace $M_{\text{IR}}$:
$$\ell_{g, c} = \log(64) + (q^{\text{pre,scaled}}_{g, \text{IR}})^\top \mu_c + \min\!\left(\frac{\lambda_{\text{var}}}{2} \sum_{j \in M_{\text{IR}}} \left(q^{\text{pre,scaled}}_{g, j} \, \sigma_{c, j}\right)^2,\; 2.0\right)$$
where $\lambda_{\text{var}} = 0.0$ by default (`G9_FOLD_RES_VAR`, pure first-order Jensen lower bound; set `0.5` for second-order diagonal key variance). `k_fold_v4_combine` merges hot splits, selected cold splits, and residual splits via online log-sum-exp, optionally adding learned per-head attention sink logits (`d_sink`, used by Flint) and applying the post-attention sigmoid gate (`d_gate`, used by Qwen3.5).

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
| `src/kernels/fold_kv.h` | `FoldKvCache` host class (`init`, `reset`, `ingest`, `materialize_prefill`, `materialize_sparse_prefill`, `ingest_prefill`, `wait_prefill_ingest`, `gather_kv`, `indexed_mqa_decode`, `decode_attn`), `FoldKvLayout` strided layout descriptor, and pure-host auto-routing estimators (`fold_kv_estimate_bytes`, `fold_kv_should_enable`, `fold_kv_resolve_fallback`). |
| `src/kernels/fold_kv.hip` | All HIP kernels (`k_fold_v4_init_mu`, `k_fold_v4_pack_batch`, `k_fold_v4_unpack_cold`, `k_fold_v4_copy_hot_to_lin`, `k_fold_v4_copy_lin_to_lin`, `k_fold_v4_copy_lin_to_hot`, `k_fold_v4_gather_kv`, `k_fold_v4_indexed_mqa_tiles`, `k_fold_v4_prep_q`, `k_fold_v4_score_pages`, `k_fold_v4_refine_s15`, `k_fold_v4_select_pages`, `k_fold_v4_prep_q_prefill`, `k_fold_v4_score_pages_prefill`, `k_fold_v4_select_pages_prefill`, `k_fold_v4_decode_split`, `k_fold_v4_residual_split`, `k_fold_v4_combine`). |
| `src/core/fit.h`, `src/core/fit.cpp` | `fold_kv_enabled(kv_type)` flag detection and Fold-KV-aware VRAM fit plans (`fit_qwen_est`, `fit_flint`, `fit_glimmer_est`). |
| `tools/g9-gen.cpp`, `tools/g9-kld.cpp`, `tools/g9-server.cpp` | `--kv fold`, `--fold-kv`, and `--fallback-kv <mode>` CLI parsing. |

### 2.2 Strided Layout & Prefill / Decode Lifecycle
Backends store KV caches in different memory layouts (token-major `[T, Hkv, d]`, head-major `[Hkv, T, d]`, or interleaved `[T, 2, Hkv, d]`). `FoldKvLayout{row_stride, head_stride}` decouples all kernels from backend buffer layout without extra transposes:
1. **Prefill (`nt > 1`)**:
   - `wait_prefill_ingest` synchronizes the compute stream against any in-flight side-stream packing from the previous layer before writing the new chunk to the shared 1-layer FP16 scratch buffer (`fold_pf_k_`, `fold_pf_v_`).
   - If `pbase > 0`, `materialize_sparse_prefill` (enabled by default; set `G9_FOLD_PF_SPARSE=0` for dense `materialize_prefill`) extracts up to 16 XAttention unaveraged strided query probes with Prism spectral RMS energy calibration, scores all cold pages via bath-centered `sdot4` + variance protection, selects the top-`G9_FOLD_PF_K` pages in $O(M)$ via a 64-bin histogram with edge pinning, unpacks those exact pages, and appends a FlashPrefill V2 zero-order mean-correction summary page (up to 64 temporal-bucket mean K/V tokens) covering all unselected cold pages before the hot tail and new chunk.
   - `ingest_prefill` dispatches KIVI-3/H32 packing + radar indexing + hot-ring updates asynchronously on a refcounted per-device non-blocking side HIP stream (`G9_FOLD_ASYNC_INGEST=1`, default on), overlapping KV archival with the backend's native FP16 prefill attention kernel (`attention_pf2` / `k_attn_pf2`, with SpargeAttn Stage-2 wave-uniform online softmax $PV$ tile skip).
2. **Decode (`nt == 1`)**:
   - Backend writes the new token directly to `slot = fold_hot_slot(n_past, FOLD_HOT_SINK_CAP)` in its per-layer FP16 hot ring.
   - `ingest` packs any page that just crossed the hot window boundary.
   - **Radar path** (Qwen3.5, Glimmer, Flint, Cascade-3): `decode_attn` runs `prep_q -> score_pages -> refine_s15 -> select_pages -> decode_split (+ residual_split) -> combine` (with optional `G9_FOLD_STRIDE > 1` periodic page-selection reuse when `M` is unchanged). When `M == 0` or `M <= k_min` (short context where all history still fits inside the 1,028-row hot ring), `decode_attn` returns `false` and the backend runs its native dense FP16 FlashDecode directly on the hot ring.
   - **Native-indexer path** (NemoChonk, `skip_radar = true`): NemoChonk's own sparse indexer selects top-$k$ token positions, and `indexed_mqa_decode` (`k_fold_v4_indexed_mqa_tiles`) fuses hot-ring FP16 reads and cold-archive Lloyd-Max K/V dequantization directly into NemoChonk's `attention_partials` tiles (`[heads, tiles, d+2]`) consumed by `merge_attention`, eliminating the per-layer `gather_kv -> FP16 scratch` round-trip during decode.

### 2.3 Backend Integration Matrix
| Backend | Source Files | Folded Layers | Layout (`row_stride`, `head_stride`) | Radar | Native Fallback Modes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5 / Qwen3.8** | `src/models/qwen3.8-27b/qwen35.hip` | Full attention layers (`!is_recr`, trunk) | Token-major `(Hkv*d, d)` | Enabled (`d=256`, partial RoPE `rope_dims=64`) | `f16`, `q8_0`, `tq4` (`hd=256, gqa<=8`) |
| **Muse Glimmer 1.5** | `src/models/muse-glimmer/glimmer.hip` | Global NoPE layers (`!is_swa`) | Token-major `(Hkv*d, d)` | Enabled (`d=128`, NoPE `rope_dims=0`) | `f16`, `q8_0`, `f16-q8_0` |
| **Flint** | `src/models/flint/flint.hip` | Full NoPE layers (`!swa && !rope`) | Head-major `(d, rows*d)` | Enabled (`d=128/256`, NoPE, learned `d_sink`) | `f16` |
| **Nemotron-Cascade-3** | `src/models/nemotron-cascade3/cascade.hip` | 6 NoPE attention layers (`Hkv=2, G=16`) | Interleaved `(512, 128)` | Enabled (`d=128`, NoPE) | `f16` |
| **NemoChonk** | `src/models/nemochonk/nemochonk.hip` | 8 indexed MQA layers (`d=256` split as `2 x 128`) | Token-major `(d, 128)` | Disabled (`skip_radar=true`, fused `indexed_mqa_decode`) | `f16` |
| **Qwen4 (QSA)** | `src/models/qwen4/qwen4.hip` | 10 QSA attention layers (`H=16, Hkv=2, d=256`) | In-VRAM QSA Fold-KV archive (`4096` ring + `8192` block cache) | Native QSA pooled indexer (`rope_dims=64`) | `f16` |
| **Inkling 2 Mini** | `src/models/inkling/inkling.hip` | 8 looped full-attention visits (blocks `5, 11, 17, 23`) | Token-major `(Hkv*d, d)` (`Hkv=8, G=3, d=128`) | Enabled (`d=128`, NoPE `rope_dims=0`) | `f16` |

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
   - If `fold_bytes < fallback_bytes`, Fold-KV v4.4 activates.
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
| `G9_FOLD_COLD_K_GAIN` | `1.0172` | MMSE Cold-K Temperature Equalization multiplier ($1/(1 - D_3)$) applied to cold dequantized keys in `decode_split` and `indexed_mqa_decode` (`1.0` to disable). |
| `G9_FOLD_S15_K` | `24` | Stage-1.5 exact cold-token pre-RoPE refinement candidate count (`0` to disable, max `128`). |
| `G9_FOLD_S15_PAIR` | `0.50` | Coherent adjacent-token pair weight $w_{\text{pair}}$ in Stage-1.5 refinement ($\max(s_t, w_{\text{pair}}(s_t + s_{t+1}))$, `0.0` for single-token max only). |
| `G9_FOLD_HT_TAIL` | `0` | Opt-in exact systematic PPS Horvitz–Thompson tail survey (`0..8` extra cold pages per step with logit shift $\delta_j = -\log \pi_j$, Philox4x32-10). |
| `G9_FOLD_STRIDE` | `1` | Periodic cold-page radar stride (`1..16`); when `> 1` and `M` is unchanged, reuses `d_sel_pages` across steps to amortize scoring/selection. |
| `G9_FOLD_ASYNC_INGEST` | `1` | Overlap `ingest_prefill` (KIVI-3/H32 packing + hot-ring copy) on a per-device non-blocking side HIP stream concurrent with prefill attention. |
| `G9_FOLD_PF_SPARSE` | `1` | Default-on block-sparse prefill compaction (`materialize_sparse_prefill`: XAttention strided probes + Prism RMS calibration + FlashPrefill V2 histogram top-$k$ & zero-order mean summary page; set `0` for dense). |
| `G9_FOLD_PF_K` | `48` | Top-$k$ cold pages materialized per KV head when `G9_FOLD_PF_SPARSE=1` (range `8..128`). |
| `G9_CASCADE_PF2` | `1` | Tiled GQA-shared FP16 FlashPrefill (`attention_pf2`) on Cascade-3 (`0` to fall back to the 1-query/block kernel). |

---

## 4. Observed Measurements (AMD Instinct MI50 32 GB, `gfx906`)

All **7** Fold-KV-compatible backends were benchmarked across a unified stepped context sweep from **16K to model max context (256K or 1M tokens)** with stepped multi-needle NIAH (**10 → 640 needles**, doubling at every step across varying depths) on dual AMD Instinct MI50 32 GB GPUs (`gfx906`) capped at **178 W** each (`CI run 52921033388`, `ruby-gfx906@846c32b`), comparing native **`--kv f16`** against **`--kv fold`** (`fold_baseline`).

### 4.1 Qwen3.8-27B-UD-IQ3_XXS
16 folded full-attention layers (`H=24, Hkv=4, d=256, rope_dims=64`, max ctx `262,144`):

| Context | Mode | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`13,298` tok, 10N) | `--kv f16` | `13.8 GB` | `306.2` | `35.1` | `10/10` (`100.0%`) |
| **16K** (`13,298` tok, 10N) | `--kv fold` | **`13.3 GB` (`-0.5 GB`)** | **`307.8` (`+0.5%`)** | `34.1` (`-2.8%`) | **`10/10` (`100.0%`)** |
| **32K** (`28,147` tok, 20N) | `--kv f16` | `14.9 GB` | `267.1` | `33.3` | `20/20` (`100.0%`) |
| **32K** (`28,147` tok, 20N) | `--kv fold` | **`13.8 GB` (`-1.1 GB`)** | **`267.9` (`+0.3%`)** | **`33.8` (`+1.5%`)** | **`20/20` (`100.0%`)** |
| **64K** (`58,103` tok, 40N) | `--kv f16` | `17.0 GB` | `217.5` | `30.2` | `40/40` (`100.0%`) |
| **64K** (`58,103` tok, 40N) | `--kv fold` | **`14.6 GB` (`-2.4 GB`)** | **`218.1` (`+0.3%`)** | **`33.4` (`+10.6%`)** | **`40/40` (`100.0%`)** |
| **128K** (`118,810` tok, 80N) | `--kv f16` | `21.3 GB` | `155.9` | `25.6` | `80/80` (`100.0%`) |
| **128K** (`118,810` tok, 80N) | `--kv fold` | **`16.0 GB` (`-5.3 GB`)** | **`156.4` (`+0.3%`)** | **`32.5` (`+27.0%`)** | `79/80` (`98.8%`) |
| **256K** (`241,810` tok, 160N) | `--kv f16` | `29.9 GB` | `99.8` | `19.6` | `160/160` (`100.0%`) |
| **256K** (`241,810` tok, 160N) | `--kv fold` | **`18.9 GB` (`-11.0 GB`)** | **`100.1` (`+0.3%`)** | **`30.9` (`+57.7%` / `1.58×`)** | `4/160` (`2.5%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Qwen3.8-27B Decode Speed](charts/qwen38_decode.svg) | ![Qwen3.8-27B Prefill Speed](charts/qwen38_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Qwen3.8-27B VRAM Usage](charts/qwen38_vram.svg) | ![Qwen3.8-27B Needle Recall](charts/qwen38_needle.svg) |

### 4.2 NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS
8 folded indexed MQA layers (`d=256` packed as `2 x 128`, `skip_radar=true`, fused `indexed_mqa_decode`, max ctx `1,048,576`):

| Context | Mode | Total VRAM (Free After Load) | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`12,268` tok, 10N) | `--kv f16` | `26.81 GB` (`7.02 GiB` free) | `439.3` | `49.8` | `10/10` (`100.0%`) |
| **16K** (`12,268` tok, 10N) | `--kv fold` | **`26.74 GB` (`-0.07 GB` / `7.08 GiB` free)** | **`442.5` (`+0.7%`)** | `46.4` (`-6.8%`) | **`10/10` (`100.0%`)** |
| **32K** (`25,737` tok, 20N) | `--kv f16` | `26.97 GB` (`6.86 GiB` free) | `430.0` | `39.8` | `20/20` (`100.0%`) |
| **32K** (`25,737` tok, 20N) | `--kv fold` | **`26.84 GB` (`-0.13 GB` / `6.99 GiB` free)** | **`436.5` (`+1.5%`)** | `38.1` (`-4.3%`) | **`20/20` (`100.0%`)** |
| **64K** (`52,853` tok, 40N) | `--kv f16` | `27.31 GB` (`6.55 GiB` free) | `410.9` | `26.1` | `40/40` (`100.0%`) |
| **64K** (`52,853` tok, 40N) | `--kv fold` | **`27.02 GB` (`-0.29 GB` / `6.82 GiB` free)** | **`418.5` (`+1.8%`)** | **`27.7` (`+6.1%`)** | **`40/40` (`100.0%`)** |
| **128K** (`107,407` tok, 80N) | `--kv f16` | `27.98 GB` (`5.93 GiB` free) | `375.9` | `16.6` | `79/80` (`98.8%`) |
| **128K** (`107,407` tok, 80N) | `--kv fold` | **`27.39 GB` (`-0.59 GB` / `6.47 GiB` free)** | **`383.0` (`+1.9%`)** | **`17.7` (`+6.6%`)** | **`79/80` (`98.8%`)** |
| **256K** (`218,114` tok, 160N) | `--kv f16` | `29.32 GB` (`4.67 GiB` free) | `320.6` | `9.85` | `155/160` (`96.9%`) |
| **256K** (`218,114` tok, 160N) | `--kv fold` | **`28.10 GB` (`-1.22 GB` / `5.81 GiB` free)** | **`326.5` (`+1.8%`)** | **`10.20` (`+3.6%`)\*** | `0/160` (early EOS) |
| **512K** (`439,711` tok, 320N) | `--kv f16` | `32.01 GB` (`2.17 GiB` free) | `236.3` | `5.45` | `313/320` (`97.8%`) |
| **512K** (`439,711` tok, 320N) | `--kv fold` | **`29.44 GB` (`-2.57 GB` / `4.56 GiB` free)** | **`251.9` (`+6.6%`)** | **`5.65` (`+3.7%`)** | **`314/320` (`98.1%`)** |
| **1M** (`1,048,576` ctx, 640N) | `--kv f16` | OOM (`FAIL(1)`, max ctx `715,225`) | — | — | — |
| **1M** (`1,048,576` ctx, 640N) | `--kv fold` | OOM (`FAIL(134)`, prompt workspace OOM) | — | — | — |

\* At 256K, `fold_baseline` emitted a 1-token early EOS (`0.098 s`); at 512K it generated the full 2,823-token response and matched/exceeded `--kv f16` recall (`314/320` vs `313/320`).

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![NemoChonk Decode Speed](charts/nemochonk_decode.svg) | ![NemoChonk Prefill Speed](charts/nemochonk_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![NemoChonk VRAM Usage](charts/nemochonk_vram.svg) | ![NemoChonk Needle Recall](charts/nemochonk_needle.svg) |

### 4.3 Muse-Glimmer-1.5-30B-UD-IQ2_XXS
13 folded global NoPE layers + 39 SWA layers (`H=32, Hkv=2, G=16, d=128`, `rope_dims=0`, max ctx `1,048,576`):

| Context | Mode | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`11,307` tok, 10N) | `--kv f16` | `12.2 GB` | `292.5` | `32.4` | `10/10` (`100.0%`) |
| **16K** (`11,307` tok, 10N) | `--kv fold` | **`12.1 GB` (`-0.1 GB`)** | **`294.1` (`+0.5%`)** | `32.0` (`-1.2%`) | **`10/10` (`100.0%`)** |
| **32K** (`23,719` tok, 20N) | `--kv f16` | `12.4 GB` | `276.8` | `31.2` | `20/20` (`100.0%`) |
| **32K** (`23,719` tok, 20N) | `--kv fold` | **`12.2 GB` (`-0.2 GB`)** | **`278.7` (`+0.7%`)** | **`32.0` (`+2.6%`)** | `18/20` (`90.0%`) |
| **64K** (`48,707` tok, 40N) | `--kv f16` | `12.9 GB` | `249.3` | `29.5` | `40/40` (`100.0%`) |
| **64K** (`48,707` tok, 40N) | `--kv fold` | **`12.4 GB` (`-0.5 GB`)** | **`250.6` (`+0.5%`)** | **`31.8` (`+7.8%`)** | **`40/40` (`100.0%`)** |
| **128K** (`99,012` tok, 80N) | `--kv f16` | `13.7 GB` | `208.2` | `25.6` | `80/80` (`100.0%`) |
| **128K** (`99,012` tok, 80N) | `--kv fold` | **`12.8 GB` (`-0.9 GB`)** | **`209.0` (`+0.4%`)** | **`31.2` (`+21.9%`)** | `69/80` (`86.2%`) |
| **256K** (`201,228` tok, 160N) | `--kv f16` | `15.5 GB` | `156.0` | `20.9` | `159/160` (`99.4%`) |
| **256K** (`201,228` tok, 160N) | `--kv fold` | **`13.4 GB` (`-2.1 GB`)** | **`156.6` (`+0.4%`)** | **`30.8` (`+47.4%` / `1.47×`)** | `62/160` (`38.8%`) |
| **512K** (`405,829` tok, 320N) | `--kv f16` | `19.0 GB` | `104.0` | `15.2` | `312/320` (`97.5%`) |
| **512K** (`405,829` tok, 320N) | `--kv fold` | **`14.7 GB` (`-4.3 GB`)** | **`104.1` (`+0.1%`)** | **`29.4` (`+93.4%` / `1.93×`)** | `0/320` (`0.0%`) |
| **1M** (`814,863` tok, 640N) | `--kv f16` | `26.0 GB` | `62.5` | `9.8` | `284/640` (`44.4%`) |
| **1M** (`814,863` tok, 640N) | `--kv fold` | **`17.1 GB` (`-8.9 GB`)** | `62.3` (`-0.3%`) | **`27.3` (`+178.6%` / `2.79×`)** | `100/640` (`15.6%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Muse-Glimmer Decode Speed](charts/glimmer_decode.svg) | ![Muse-Glimmer Prefill Speed](charts/glimmer_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Muse-Glimmer VRAM Usage](charts/glimmer_vram.svg) | ![Muse-Glimmer Needle Recall](charts/glimmer_needle.svg) |

### 4.4 Flint v1.1 (`flint-v1.1-UD-Q4_K_XL`)
14 folded full NoPE layers + 35 SWA layers (`H=32, Hkv=4, G=8, d=128`, `rope_dims=0`, learned `d_sink`, max ctx `262,144`):

| Context | Mode | KV Cache (Total VRAM) | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`11,444` tok, 10N) | `--kv f16` | `0.58 GB` (`25.9 GB`) | `1807.9` | `100.5` | `10/10` (`100.0%`) |
| **16K** (`11,444` tok, 10N) | `--kv fold` | **`0.31 GB` (`25.7 GB`, `-0.2 GB`)** | `1741.3` (`-3.7%`) | `98.8` (`-1.7%`) | **`10/10` (`100.0%`)** |
| **32K** (`24,007` tok, 20N) | `--kv f16` | `1.05 GB` (`26.4 GB`) | `1481.7` | `90.8` | `20/20` (`100.0%`) |
| **32K** (`24,007` tok, 20N) | `--kv fold` | **`0.47 GB` (`25.9 GB`, `-0.5 GB`)** | `1473.5` (`-0.6%`) | `90.6` (`-0.2%`) | `2/20` (`10.0%`) |
| **64K** (`49,299` tok, 40N) | `--kv f16` | `1.99 GB` (`27.3 GB`) | `1051.0` | `75.1` | `30/40` (`75.0%`) |
| **64K** (`49,299` tok, 40N) | `--kv fold` | **`0.80 GB` (`26.3 GB`, `-1.0 GB`)** | `1043.0` (`-0.8%`) | **`89.1` (`+18.6%`)** | `6/40` (`15.0%`) |
| **128K** (`100,211` tok, 80N) | `--kv f16` | `3.87 GB` (`29.2 GB`) | `657.9` | `56.0` | `80/80` (`100.0%`) |
| **128K** (`100,211` tok, 80N) | `--kv fold` | **`1.45 GB` (`27.0 GB`, `-2.2 GB`)** | `654.2` (`-0.6%`) | **`91.5` (`+63.4%` / `1.63×`)** | `55/80` (`68.8%`) |
| **256K** (`203,640` tok, 160N) | `--kv f16` | `7.63 GB` (`33.0 GB`) | `370.2` | `37.0` | `0/160` (`0.0%`) |
| **256K** (`203,640` tok, 160N) | `--kv fold` | **`2.75 GB` (`28.3 GB`, `-4.7 GB`)** | `369.2` (`-0.3%`) | **`85.9` (`+132.2%` / `2.32×`)** | `2/160` (`1.2%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Flint Decode Speed](charts/flint_decode.svg) | ![Flint Prefill Speed](charts/flint_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Flint VRAM Usage](charts/flint_vram.svg) | ![Flint Needle Recall](charts/flint_needle.svg) |

### 4.5 Nemotron-Labs-Cascade-3-30B-A3B (`IQ4_NL`)
6 folded NoPE attention layers + 23 Mamba2 + 23 MoE FFN layers (`H=32, Hkv=2, G=16, d=128`, `rope_dims=0`, max ctx `1,048,576`):

| Context | Mode | Peak VRAM | Prefill (tok/s, TTFT) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`13,296` tok, 10N) | `--kv f16` | `18.7 GB` | `1179.5` (`11.27s`) | `140.5` | `8/10` (`80.0%`) |
| **16K** (`13,296` tok, 10N) | `--kv fold` | **`18.6 GB` (`-0.1 GB`)** | `1071.8` (`12.40s`, `-9.1%`) | `116.6` (`-17.0%`) | `2/10` (`20.0%`) |
| **32K** (`28,145` tok, 20N) | `--kv f16` | `18.8 GB` | `1080.2` (`26.06s`) | `132.1` | `12/20` (`60.0%`) |
| **32K** (`28,145` tok, 20N) | `--kv fold` | **`18.7 GB` (`-0.1 GB`)** | `943.8` (`29.82s`, `-12.6%`) | `116.5` (`-11.8%`) | `1/20` (`5.0%`) |
| **64K** (`58,101` tok, 40N) | `--kv f16` | `19.0 GB` | `922.2` (`63.00s`) | `116.1` | `32/40` (`80.0%`) |
| **64K** (`58,101` tok, 40N) | `--kv fold` | **`18.8 GB` (`-0.2 GB`)** | `761.0` (`76.35s`, `-17.5%`) | **`124.4` (`+7.1%`)** | `0/40` (`0.0%`) |
| **128K** (`118,808` tok, 80N) | `--kv f16` | `19.4 GB` | `711.4` (`166.99s`) | `97.3` | `65/80` (`81.2%`) |
| **128K** (`118,808` tok, 80N) | `--kv fold` | **`19.0 GB` (`-0.4 GB`)** | `545.9` (`217.63s`, `-23.3%`) | **`121.8` (`+25.2%`)** | `0/80` (`0.0%`) |
| **256K** (`241,808` tok, 160N) | `--kv f16` | `20.2 GB` | `486.9` (`496.67s`) | `70.3` | `65/160` (`40.6%`) |
| **256K** (`241,808` tok, 160N) | `--kv fold` | **`19.4 GB` (`-0.8 GB`)** | `348.9` (`693.01s`, `-28.3%`) | **`117.1` (`+66.6%` / `1.67×`)** | `1/160` (`0.6%`) |
| **512K** (`488,005` tok, 320N) | `--kv f16` | `21.8 GB` | `297.9` (`1638.20s`) | `46.0` | `1/320` (`0.3%`) |
| **512K** (`488,005` tok, 320N) | `--kv fold` | **`20.1 GB` (`-1.7 GB`)** | `203.5` (`2397.84s`, `-31.7%`) | **`108.5` (`+135.9%` / `2.36×`)** | `1/320` (`0.3%`) |
| **1M** (`984,068` tok, 640N) | `--kv f16` | `25.0 GB` | `166.8` (`5899.56s`) | `27.0` | `2/640` (`0.3%`) |
| **1M** (`984,068` tok, 640N) | `--kv fold` | **`21.5 GB` (`-3.5 GB`)** | `107.8` (`9132.11s`, `-35.4%`) | **`93.9` (`+247.8%` / `3.48×`)** | `1/640` (`0.2%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Cascade-3 Decode Speed](charts/cascade3_decode.svg) | ![Cascade-3 Prefill Speed](charts/cascade3_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Cascade-3 VRAM Usage](charts/cascade3_vram.svg) | ![Cascade-3 Needle Recall](charts/cascade3_needle.svg) |

### 4.6 Qwen4-35B-A3B (`GSQ-RCO-IQ2_S`, QSA)
10 QSA attention + 30 GDN layers (`H=16, Hkv=2, d=256, rope_dims=64`, in-VRAM QSA Fold-KV archive with auto-routing below 64K, max ctx `1,048,576`):

| Context | Mode | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`13,298` tok, 10N) | `--kv f16` | `13.4 GB` | `1354.2` | `84.5` | `10/10` (`100.0%`) |
| **16K** (`13,298` tok, 10N) | `--kv fold` (auto → `f16`) | `13.4 GB` (`0.0 GB`) | `1345.3` (`-0.7%`) | **`92.2` (`+9.1%`)** | **`10/10` (`100.0%`)** |
| **32K** (`28,147` tok, 20N) | `--kv f16` | `13.8 GB` | `1369.7` | `84.6` | `20/20` (`100.0%`) |
| **32K** (`28,147` tok, 20N) | `--kv fold` (auto → `f16`) | `13.8 GB` (`0.0 GB`) | **`1379.2` (`+0.7%`)** | **`92.1` (`+8.9%`)** | **`20/20` (`100.0%`)** |
| **64K** (`58,103` tok, 40N) | `--kv f16` | `14.6 GB` | `1377.7` | `83.5` | `40/40` (`100.0%`) |
| **64K** (`58,103` tok, 40N) | `--kv fold` (QSA active) | **`14.3 GB` (`-0.3 GB`)** | `1267.7` (`-8.0%`) | **`88.1` (`+5.5%`)** | **`40/40` (`100.0%`)** |
| **128K** (`118,810` tok, 80N) | `--kv f16` | `16.2 GB` | `1356.5` | `82.6` | `80/80` (`100.0%`) |
| **128K** (`118,810` tok, 80N) | `--kv fold` | **`14.7 GB` (`-1.5 GB`)** | `1177.2` (`-13.2%`) | **`87.9` (`+6.4%`)** | **`80/80` (`100.0%`)** |
| **256K** (`241,810` tok, 160N) | `--kv f16` | `19.3 GB` | `1300.9` | `75.0` | `160/160` (`100.0%`) |
| **256K** (`241,810` tok, 160N) | `--kv fold` | **`15.5 GB` (`-3.8 GB`)** | `1083.6` (`-16.7%`) | **`80.3` (`+7.1%`)** | **`160/160` (`100.0%`)** |
| **512K** (`488,007` tok, 320N) | `--kv f16` | `25.5 GB` | `1206.7` | `67.0` | `3/320` (`0.9%`) |
| **512K** (`488,007` tok, 320N) | `--kv fold` | **`17.0 GB` (`-8.5 GB`)** | `980.7` (`-18.7%`) | **`71.8` (`+7.2%`)** | `0/320` (`0.0%`) |
| **1M** (`984,070` tok, 640N) | `--kv f16` | OOM (`FAIL(1)`, needs `39.1 GB`) | — | — | — |
| **1M** (`984,070` tok, 640N) | `--kv fold` | **`20.1 GB` (survives 1M)** | **`852.1`** | **`58.2`** | `2/640` (`0.3%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Qwen4 Decode Speed](charts/qwen4_decode.svg) | ![Qwen4 Prefill Speed](charts/qwen4_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Qwen4 VRAM Usage](charts/qwen4_vram.svg) | ![Qwen4 Needle Recall](charts/qwen4_needle.svg) |

### 4.7 Inkling-2-Mini (`GSQ-RCO-IQ3_S`)
24 blocks / 48 looped evaluations (8 full-attention visits across blocks `5, 11, 17, 23`, `H=24, Hkv=8, G=3, d=128`, `rope_dims=0`, max ctx `1,048,576`):

| Context | Mode | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16K** (`12,545` tok, 10N) | `--kv f16` | `13.2 GB` | `411.2` | `77.7` | `10/10` (`100.0%`) |
| **16K** (`12,545` tok, 10N) | `--kv fold` | **`13.0 GB` (`-0.2 GB`)** | **`429.4` (`+4.4%`)** | `70.8` (`-8.9%`) | **`10/10` (`100.0%`)** |
| **32K** (`26,316` tok, 20N) | `--kv f16` | `13.7 GB` | `395.2` | `74.1` | `20/20` (`100.0%`) |
| **32K** (`26,316` tok, 20N) | `--kv fold` | **`13.3 GB` (`-0.4 GB`)** | **`412.0` (`+4.3%`)** | `70.8` (`-4.5%`) | **`20/20` (`100.0%`)** |
| **64K** (`54,040` tok, 40N) | `--kv f16` | `14.8 GB` | `363.1` | `68.1` | `40/40` (`100.0%`) |
| **64K** (`54,040` tok, 40N) | `--kv fold` | **`13.7 GB` (`-1.1 GB`)** | **`376.5` (`+3.7%`)** | **`68.9` (`+1.2%`)** | `38/40` (`95.0%`) |
| **128K** (`109,808` tok, 80N) | `--kv f16` | `17.0 GB` | `311.3` | `57.1` | `80/80` (`100.0%`) |
| **128K** (`109,808` tok, 80N) | `--kv fold` | **`14.6 GB` (`-2.4 GB`)** | **`320.2` (`+2.9%`)** | **`69.2` (`+21.2%`)** | `12/80` (`15.0%`) |
| **256K** (`222,941` tok, 160N) | `--kv f16` | `21.3 GB` | `240.2` | `43.7` | `159/160` (`99.4%`) |
| **256K** (`222,941` tok, 160N) | `--kv fold` | **`16.3 GB` (`-5.0 GB`)** | **`244.5` (`+1.8%`)** | **`67.0` (`+53.3%` / `1.53×`)** | `148/160` (`92.5%`) |
| **512K** (`449,394` tok, 320N) | `--kv f16` | `29.8 GB` | `163.8` | `29.8` | `314/320` (`98.1%`) |
| **512K** (`449,394` tok, 320N) | `--kv fold` | **`19.8 GB` (`-10.0 GB`)** | **`164.6` (`+0.5%`)** | **`62.8` (`+110.7%` / `2.11×`)** | `2/320` (`0.6%`) |
| **1M** (`902,114` tok, 640N) | `--kv f16` | OOM (`FAIL(2)`, needed `2048 MB` more) | — | — | — |
| **1M** (`902,114` tok, 640N) | `--kv fold` | **`26.6 GB` (survives 1M)** | **`99.6`** | **`56.2`** | `5/640` (`0.8%`) |

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Inkling Decode Speed](charts/inkling_decode.svg) | ![Inkling Prefill Speed](charts/inkling_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Inkling VRAM Usage](charts/inkling_vram.svg) | ![Inkling Needle Recall](charts/inkling_needle.svg) |

---

## 5. Caveats, Drawbacks, and Bottlenecks

### 5.1 Caveats & Feature Constraints
- **Single-slot only when Fold-KV is active**: Fold-KV currently supports `--slots 1` on Glimmer, Flint, Cascade-3, NemoChonk, Qwen4, and Inkling (on Qwen3.5, `o.reader` is excluded). Multi-slot serving should use `--kv q8_0` or `--kv tq4`.
- **HIP decode graphs disabled when Fold-KV is active**: Dynamic `k_eff` page selection and per-step ring/pack transitions disable `DGraphs` on Glimmer and NemoChonk while Fold-KV is active (graphs remain enabled whenever auto-routing falls back to `f16` / `q8_0`).
- **MTP / speculative decoding**: Disabled with `--kv fold` on NemoChonk (`--mtp-file none` required when Fold-KV is active).
- **Short-context `M <= k_min` behavior**: While `n_kv <= 1028`, all tokens remain in the FP16 hot ring. Even with `G9_FOLD_FORCE=1`, radar-based backends fall back to native dense FP16 decode until enough cold pages exist.

### 5.2 Quality Drawbacks
- **Lossy 3-bit quantization & radar recall decay at high needle density**: KIVI-3 + top-$k$ radar (`k_eff=[8,16]`) maintains `95%–100%` recall on moderate contexts (`16K–64K` on Qwen3.8, Glimmer, Inkling; `16K–256K` exact `160/160` on Qwen4 QSA), but drops sharply on dense multi-needle prompts (`160–640` needles at `256K–1M`) on radar-based backends when the required facts exceed the active page budget. On NemoChonk (which uses its native FP16 sparse indexer for retrieval and KIVI-3 only for payload storage), 512K recall matches `--kv f16` (`314/320` vs `313/320`).
- **Uncompressed indexer overhead on NemoChonk**: NemoChonk keeps its FP16 sparse-indexer keys (`index_dim`) uncompressed alongside KIVI-3 KV, capping whole-cache compression to `~2.1x` rather than the `~3.8–4.0x` achieved on pure-attention KV layers.

### 5.3 Performance & Memory Bottlenecks
- **Shared 1-layer FP16 prefill scratch**: Multi-token prefill materializes the full `[0..pbase-1]` history into one linear FP16 scratch buffer (`fold_pf_k_`, `fold_pf_v_`) per layer pass. This keeps prefill attention at full FP16 speed, but:
  1. Adds $1 \times C \cdot b_{\text{f16}}$ VRAM overhead (creating the short-context crossover $C^*$, which auto-routing mitigates).
  2. Adds an unpack + re-pack pass during multi-chunk prefill; with async side-stream `ingest_prefill` overlap enabled by default (`G9_FOLD_ASYNC_INGEST=1`), prefill throughput stays within `0.1%–1.3%` of `--kv f16` at 16K–32K on Qwen3.8-27B, Muse-Glimmer, and Flint, and reaches `1.68×–2.30×` faster than `--kv f16` on Cascade-3 via tiled `attention_pf2` + MoE host-sync removal.
- **Linear $O(M)$ radar scan on decode**: `k_fold_v4_score_pages` scans all $4M$ `int8` sub-block centroids per decode step. With `v_dot4_i32_i8` this is negligible through 128K (`M = 2048` pages), where reduced HBM KV bandwidth yields `+15%` to `+22%` faster decode than FP16, but at extreme contexts ($\ge 512\text{K}$) a hierarchical or IVF index would be needed to keep scoring sub-linear.
- **Per-head `d <= 256` kernel limit**: `FOLD_MAX_D = 256` is fixed by shared-memory staging (`s_row`, `s_q3`). Models with wider heads (like NemoChonk's `d = 512`) work around this by slicing each head into `d / 128` virtual 128-dim heads with `skip_radar = true`.

---

## 6. Attributions

Only mathematical formulations and architectural concepts actually used in this implementation are attributed below:

- **Coherence LLM v1.4 (`project-89/coherence-llm`) & Coherence Lattice (`project-89/coherence-lattice`)** — [github.com/project-89/coherence-llm](https://github.com/project-89/coherence-llm), [github.com/project-89/coherence-lattice](https://github.com/project-89/coherence-lattice):
  - Reversible hot/cold virtual-memory KV cache split (flat on-accelerator FP16 hot window paired with a 3-bit KIVI cold archive that unfolds top-$k$ pages on demand).
  - Pre-RoPE RoPE-invariant subspace ($M_{\text{IR}}$) frequency cutoff ($\theta_i (B - 1) < \pi/2$), centered pre-RoPE $M_{\text{IR}}$ centroid radar, and Stage-1.5 exact cold-token + coherent-pair pre-RoPE refinement (`k_fold_v4_refine_s15`).
  - Participation Ratio ($\text{PR} = 1 / \sum_r p_r^2$) applied to top-$K$ page scores to determine the adaptive unfolded page budget $k_{\text{eff}}$.
- **Flat Inference v7.1** — S. Fourdrinier, *"Flat Inference: Breaking Out of the Box"* ([github.com/sfourdrinier/flat-inference](https://github.com/sfourdrinier/flat-inference), Dec 2026):
  - Order-32 normalized Sylvester–Hadamard (`H32`) block rotation prior to low-bit KV quantization (rotating `q` once per head and inverse-rotating the accumulated value output once), log-normal within-page spread bonus ($m_{hj} + \sigma_{hj}^2 / 2$) in radar page scoring, and systematic PPS Horvitz–Thompson tail sampling with logit shift $\delta_j = -\log \pi_j$ via Philox4x32-10.
- **HorizonKV** — A. Hart, *"HorizonKV Technical Report"* ([github.com/ashhart/HKV](https://github.com/ashhart/HKV)):
  - Zero-Drop Value Moment Residual collapsing pruned cold blocks into virtual log-sum-exp residual splits merged in Split-K combine, anchored on the RoPE-invariant content subspace.
- **RetrievalAttention / RetroInferV2** — Microsoft Research ([github.com/microsoft/RetrievalAttention](https://github.com/microsoft/RetrievalAttention)):
  - Second-order diagonal key variance correction ($\frac{1}{2} q^\top \operatorname{diag}(\sigma_c^2) q$) for pruned cluster/page attention estimation, and fused sparse-attention dequantization without intermediate KV gather buffers.
- **StrideKV** — iPPLab ([github.com/iPPLab/StrideKV](https://github.com/iPPLab/StrideKV)):
  - Periodic retrieval-stride reuse (`G9_FOLD_STRIDE`), amortizing cold-page scoring and selection across consecutive decode steps while the cold page count $M$ is unchanged.
- **PhaseAttn v3.0 / v6–v7** — J. Jackson, *"PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing & Spherical Lattice KV Compression for Native 1M-Context LLMs"* ([github.com/jacksonjp0311-gif/phase-attn](https://github.com/jacksonjp0311-gif/phase-attn)):
  - Pre-RoPE carrier mean subtraction prior to quantization, zero-shared-memory 8-level (`phase_q3`) / 4-level (`phase_q2`) optimal Gaussian Lloyd-Max quantization with LSQ scale refinement, asymmetric key-dominant rate allocation ($R_K > R_V$), and MMSE Cold-K Temperature Equalization ($1/(1 - D_3) \approx 1.0172$).
- **Lloyd-Max Scalar Quantization** — J. Max, *"Quantizing for Minimum Distortion"* (IRE Trans. Inf. Theory, 1960); S. Lloyd (1982):
  - Optimal 8-level $\mathcal{N}(0, 1)$ scalar quantizer centroids and decision thresholds.
- **KIVI** — Z. Liu et al., *"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"* (ICML 2024):
  - Per-channel key quantization across tokens and per-token value quantization across dimension groups, adapted here to 3-bit (`10 x 3-bit` codes per `uint32_t`).
- **StreamingLLM / Attention Sinks** — G. Xiao et al., *"Efficient Streaming Language Models with Attention Sinks"* (ICLR 2024):
  - Permanently retaining the initial $S = 4$ sink tokens in the FP16 hot ring buffer.
- **FlashPrefill V2** ([arXiv:2608.19758](https://arxiv.org/abs/2608.19758), Aug 2026):
  - $O(M)$ dynamic threshold/64-bin histogram block selection with edge pinning (`k_fold_v4_select_pages_prefill`) and zero-order mean-correction summary page over pruned cold blocks (`k_fold_v4_pack_pf_mean_summary`).
- **XAttention** — R. Xu et al., *"XAttention: Block Sparse Attention with Antidiagonal Scoring"* (ICML 2025, [arXiv:2503.16428](https://arxiv.org/abs/2503.16428)):
  - Exact unaveraged strided query probing across prefill chunks (`k_fold_v4_prep_q_prefill`, `FOLD_PF_QGROUPS = 16`), eliminating query-averaging dilution.
- **Prism** (ICML 2026, [arXiv:2602.08426](https://arxiv.org/abs/2602.08426)):
  - Spectral RMS energy calibration ($\alpha_{\text{prism}} = \operatorname{clamp}(\sqrt{\|q\|^2 / \|q_{\text{IR}}\|^2}, 1.0, 2.5)$) compensating for high-frequency RoPE dimensions masked out by $M_{\text{IR}}$.
- **SpargeAttn** — J. Zhang et al., *"SpargeAttn: Accurate Sparse Attention Accelerating Any Model Inference"* (ICML 2025, [arXiv:2502.18137](https://arxiv.org/abs/2502.18137)):
  - Stage-1 intra-block variance protection in sparse prefill radar scoring and Stage-2 wave-uniform online softmax $PV$ tile skip ($e^{-11}$ cutoff in Flint `k_attn_pf2` and Cascade-3 `attention_pf2`).
- **SageAttention / SageAttention2** — J. Zhang et al. (ICLR/ICML 2025, [arXiv:2410.02367](https://arxiv.org/abs/2410.02367), [arXiv:2411.10958](https://arxiv.org/abs/2411.10958)):
  - Channel-wise key smoothing (mean-centered INT8 key centroids) enabling accurate `v_dot4_i32_i8` dot-product scoring.
- **FlashDecoding** — T. Dao et al., *"Flash-Decoding for Long-Context Inference"* (2023):
  - Split-K parallel attention over KV blocks with online softmax (`m, l, o`) and final log-sum-exp combine reduction.

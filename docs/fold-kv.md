# Fold-KV on MI50

Use `--kv fold` or `G9_KV=fold` to request Fold. The memory planner can select a fallback at short context. Use `G9_FOLD_FORCE=1` in a controlled test to exercise Fold. Check the model log to confirm which path ran. Qwen4 uses its dense path below the native indexer threshold.

## 1. Mathematical formulation

### 1.1 Hot and cold positions

Let $n$ be the total number of visible KV rows, including the current row at decode. Let $B=64$ be the page size, $S=4$ the default number of pinned sinks, and $W=4$ the default hot window in pages. The archive contains

$$
M=\max\left(0,\left\lceil\frac{n-\min(n,S)}{B}\right\rceil-W\right)
$$

complete pages. Page $c$ contains absolute positions $[S+cB,S+(c+1)B)$. The FP16 ring supplies the sinks $[0,\min(S,n))$ and the tail $[S+MB,n)$. Its address is $p$ for a sink and $S+((p-S)\bmod 1024)$ otherwise. With the defaults, page zero first becomes cold at $n=261$. The steady-state tail contains 193–256 rows. The ring has 1,028 slots. Its physical capacity differs from the number of active hot rows.

### 1.2 Pre-RoPE archive, H32 and Lloyd–Max fitting

For one KV head of width $d$, let $d_r$ be the rotary width. $R(p)$ rotates split-half pairs $(i,i+d_r/2)$ through angle $p\theta_i$, with $\theta_i=\mathrm{base}^{-2i/d_r}$ for the standard schedule. It acts as the identity on the other channels and on NoPE heads. The encoder undoes the rotation before fitting a page.

$$
k_p^0=R(-p)k_p^{\rm post},\qquad
\begin{pmatrix}k^0_{p,i}\\ k^0_{p,i+d_r/2}\end{pmatrix}=
\begin{pmatrix}\cos(p\theta_i)&\sin(p\theta_i)\\-\sin(p\theta_i)&\cos(p\theta_i)\end{pmatrix}
\begin{pmatrix}k^{\rm post}_{p,i}\\ k^{\rm post}_{p,i+d_r/2}\end{pmatrix}.
$$

For a normalized 32-channel Hadamard transform, $H_{32}=2^{-5/2}H_2^{\otimes5}$ and $H_{32}^{-1}=H_{32}$. Let $U_K$ apply this transform to complete groups starting at channel $32\lceil d_r/32\rceil$ and $U_V$ apply it to all value groups. Both are identities when H32 is disabled. The fitted samples are $U_K k_p^0$ and $U_V v_p$.

**Key fit.** For one channel over 64 positions, start with the Welford mean $m_0=\bar x$ and population standard deviation $s_0$. Let $Q_3$ return the nearest Gaussian Lloyd–Max centroid from $\{\pm0.2450942,\pm0.7560052,\pm1.3439092,\pm2.1519927\}$. For $j=1,2$, assign codes and refit the slope.

$$
u_i^{(j)}=Q_3\left(\frac{x_i-m_{j-1}}{s_{j-1}}\right),\qquad
s_j=\max\left(0,\frac{\sum_i(x_i-\bar x)(u_i^{(j)}-\bar u^{(j)})}
{\sum_i(u_i^{(j)}-\bar u^{(j)})^2}\right).
$$

The kernel uses zero inverse scale for $s_{j-1}\le10^{-7}$. It sets the key slope to zero if $s_0\le10^{-7}$ or the centered code sum of squares is at most $10^{-5}$. The value fit uses $10^{-7}$ for both guards. The first intercept is $m_1=\bar x-s_1\bar u^{(1)}$. Write $F$ for FP16 rounding and $\gamma=1.0177$ for the default cold-key gain. The encoder keeps the second assignment and fits its stored intercept against the effective scale.

$$
s_K=F(s_2),\qquad m_K=F(\bar x-\gamma s_K\bar u^{(2)}),\qquad
\hat x_i=m_K+\gamma s_K u_i^{(2)}.
$$

Only the code term receives gain. The mean reconstruction bias in the transformed channel is $m_K+\gamma s_K\bar u^{(2)}-\bar x$. The rounded intercept leaves a small mean error. The gain approximates $1/\sqrt{1-D_3}$ for Gaussian distortion $D_3\approx0.03454$.

**Value fit.** Each token and 32-channel group uses one assignment and one slope fit. The same centered regression uses $Q_3$ by default, or $Q_2$ with levels $\{\pm0.4527800,\pm1.5104176\}$. With gain one, $s_V=F(s_1)$, $m_V=F(\bar x-s_V\bar u^{(1)})$ and $\hat x_i=m_V+s_Vu_i^{(1)}$. A 32-bit word stores ten three-bit codes or sixteen two-bit codes. At $d=128$, two-bit values reduce value code bytes from 52 to 32 per row, a 38.5% saving before metadata.

For decoded vectors $\hat x_p^K,\hat x_p^V$, the reconstructed rows in the attention frame are

$$
\hat k_p=R(p)U_K^\top\hat x_p^K,\qquad \hat v_p=U_V^\top\hat x_p^V.
$$

The attention frame, also called the lab frame, retains the absolute rotation. A kernel may equivalently transform the nonrotary query or inverse-transform a weighted value sum because H32 is linear.

### 1.3 Midpoint INT8 radar

The equations below suppress the KV head index $h$ except on the calibration mean. They apply to shared page selection. An external token or block indexer uses the same payload but supplies its own selected positions.

The shared selector divides each page into four sub-blocks of $b=16$ tokens. The mask $P$ keeps both members of a pair when its phase changes by less than a quarter turn across the sub-block. It also keeps every nonrotary channel.

$$
I=\{i<d_r/2:(b-1)\theta_i<\pi/2\},\qquad
M_{\rm IR}=I\cup(I+d_r/2)\cup[d_r,d),\qquad P=\operatorname{diag}(\mathbf1_{M_{\rm IR}}).
$$

For $d_r=64$ and base $10^7$, pairs 5–31 survive, giving 54 rotary channels. An empty mask falls back to all channels. Let $x_p=P k_p^0$. Calibration uses the first complete cold page, independently of the size of the first ingest batch. For sub-block $s$ starting at $p_0=S+cB+bs$,

$$
\mu_h=\frac1B\sum_{p=S}^{S+B-1}x_p,\qquad
\bar x_{cs}=\frac1b\sum_{p=p_0}^{p_0+b-1}x_p,\qquad
C_{cs}=R(p_0+7.5)(\bar x_{cs}-\mu_h).
$$

This is an approximation to the position-dependent scores of the individual keys. The query stays in its post-RoPE frame. For $y=C_{cs}$ or $y=Pq_g$, use $a_y=\max(\|y\|_\infty,10^{-6})/127$ and $Q(y)=\operatorname{clip}(\operatorname{round}(y/a_y),-127,127)$.

For attention scale $\alpha>0$, the page score below is in logit units. For $\alpha>10^{-7}$ the kernel ranks $D_{gc}=S_{gc}/\alpha$. The optional spread term uses $\nu_{cs}=\max(0,\overline{\|x_p\|^2}-\|\bar x_{cs}\|^2)/|M_{\rm IR}|$.

$$
S_{gc}=\max_s\left[
\alpha a_{Pq_g}a_{C_{cs}}\,Q(Pq_g)^\top Q(C_{cs})
+\min\left(\tfrac12\alpha^2\|Pq_g\|^2\nu_{cs},4\right)\right].
$$

The spread bonus affects only ranking. Disabling it removes the second term.

### 1.4 Per-head ranking, budget and refinement

For $G=H_q/H_{\rm kv}$ query heads sharing a KV head, the default decode budget and automatic candidate count are

$$
k=\min\left(M,\operatorname{clamp}\left(\left\lfloor\sqrt{MG/4}+0.5\right\rfloor,24,192\right)\right),\qquad
M_c=\min(M,2k,256).
$$

Each ranking pass standardizes the scores of each query head across its own candidate set $A$. The first pass considers all cold pages.

$$
\bar D_g=\frac1{|A|}\sum_{c\in A}D_{gc},\quad
z_{gc}=\frac{D_{gc}-\bar D_g}{\sqrt{|A|^{-1}\sum_{c\in A}(D_{gc}-\bar D_g)^2}+10^{-6}},
\quad z_c^{\rm shared}=\max_g z_{gc}.
$$

For a quota of $K$ pages, the first $\lceil K/2\rceil$ slots use the shared ranking. The other slots cycle through the heads from head zero, skipping duplicates. Radix selection and bitonic sorting use the full floating-point score. Only equal scores use ascending absolute page ID. The final page list is chronological. Exact ranking of these scores does not imply exact attention retrieval.

If $M_c>k$, the first quota is $M_c$. Refinement scores the full uncentered reconstructed keys at their own positions. With $r_{gp}=q_g^\top\hat k_p$ and default $w=0.5$,

$$
S'_{gc}=(1-w)\max_{p\in c} r_{gp}
+w\max_{p,p+1\in c}\frac{r_{gp}+r_{g,p+1}}2.
$$

The two maxima can occur at different positions. The second pass sets $D_{gc}=S'_{gc}$ and standardizes over the shortlist, applies the quota $k$, and maps the winners to absolute page IDs. With refinement disabled or $M_c\le k$, the first pass directly selects $k$ pages.

### 1.5 Split-K attention and dyadic residuals

The explicit rows $E$ contain sinks, the hot tail and every row of the selected pages. For query head $g$, an explicit logit is $\ell_{gp}=\alpha q_g^\top k_p+b_{gp}$, using reconstructed keys and values for cold rows. The optional relative bias $b_{gp}$ applies within the model’s supported distance range.

The default residual accounts for unselected pages. The encoder stores FP16 page means of **reconstructed** lab-frame keys and values, including the fitted gain, H32 reversal and absolute rotation. Each page has age $M-c$. Ages in $[2^j,2^{j+1})$ form a band. Four splits with four waves each divide the band into contiguous segments. Each segment excludes selected pages and skips empty groups.

For a nonempty segment $A$ of remaining pages, average the stored page means to obtain $\bar k_A=|A|^{-1}\sum_{c\in A}F(B^{-1}\sum_{p\in c}\hat k_p)$ and analogously $\bar v_A$. Its token count and logit are

$$
m_A=B|A|,\qquad \ell_{gA}=\log m_A+\alpha q_g^\top\bar k_A.
$$

There is no variance bonus in this logit. For equal logits, the count factor preserves the segment’s softmax mass. With exact means and no relative bias, Jensen’s inequality gives $m_A\exp(\alpha q_g^\top\bar k_A)\le\sum_{p\in A}\exp(\alpha q_g^\top\hat k_p)$, where the sum ranges over the represented tokens. Quantization and FP16 rounding limit comparisons against original FP16 attention.

Let $J$ contain the explicit rows and residual segments. The numerator uses each row value or segment mean. A learned sink with logit $\lambda_g$ contributes only to the denominator and differs from the pinned initial tokens.

$$
o_g=\frac{\sum_{j\in J}e^{\ell_{gj}}v_j}{e^{\lambda_g}+\sum_{j\in J}e^{\ell_{gj}}}.
$$

Omit the learned sink term when absent. For each split, online softmax stores its maximum $m$, shifted weight sum $l$ and shifted weighted vector $u$. The merge rescales each split by $e^{m-m_{\max}}$ before summation. A supplied output gate multiplies $o_g$ elementwise by its sigmoid.

### 1.6 Causal tiled prefill

For a batch beginning after $n_0$ rows, let $M_0$ be the number of pages already packed. The new batch starts at compact scratch offset $u=n_0-M_0B$. For a query at batch offset $i$, only positions $0\le p\le n_0+i$ are visible. The address rule is

$$
\operatorname{source}(p)=
\begin{cases}
\operatorname{scratch}[p] & p<S,\\
\operatorname{archive}[p-S] & S\le p<S+M_0B,\\
\operatorname{scratch}[p-M_0B] & p\ge S+M_0B.
\end{cases}
$$

Dense prefill covers all causally visible rows **supplied to that layer**. Indexed prefill uses the caller’s causal position list. Optional SlimInfer pruning can remove prompt rows before a layer receives them (section 3.1). The kernel decodes keys and values into shared memory one tile at a time. The layer’s logical positions determine RoPE and bias even when storage offsets change. With tile logits $x_i$, values $v_i$ and a running state $(m,l,u_v)$, the online update is

$$
m'=\max(m,\max_i x_i),\quad
l'=e^{m-m'}l+\sum_i e^{x_i-m'},\qquad
u_v'=e^{m-m'}u_v+\sum_i e^{x_i-m'}v_i.
$$

The final output before gating is $u_v/l$. A learned sink initializes the state with its logit, weight one and zero value. Otherwise the initial maximum is negative infinity and both accumulators start at zero. The GPU uses FP16 operands for paired dot products and FP32 accumulators, so small numerical differences from a dense FP32 reference are expected.

### 1.7 Memory footprint and crossover

For a KV head of width $d$, set $w_K=\lceil d/10\rceil$ and $w_V=\lceil d/10\rceil$ or $\lceil d/16\rceil$ for two-bit values. The archive cost per full-page token and head is

$$
a=4(w_K+w_V)+4d/B+4d/32\quad\text{bytes}.
$$

At $d=128$ the default costs 104 bytes for codes, 8 for key metadata and 16 for value metadata. That totals 128 bytes against 512 bytes for FP16. With shared selection, each page also stores $4d$ bytes of INT8 centroids, 16 bytes of scales, optionally 16 bytes of spread, $4d$ bytes of K/V means and $4(G+1)$ bytes of score scratch. At $G=16$ with spread this raises the per-row estimate to $128+1124/64\approx145.56$ bytes before fixed scratch.

For context capacity $C$, $L$ layers, $H$ KV heads and $N_p=\max(16,\lceil C/B\rceil+2)$ allocated pages, let $a'$ include the per-row selection overhead when enabled. Let $b_{16}=4Hd$, $T$ be shared scratch rows and $F$ the total fixed scratch in bytes. A common geometry has approximate cost

$$
V_{\rm fold}\approx L\min(C,S+1024)b_{16}+Tb_{16}+LN_pBH a'+F.
$$

With $C$ above ring capacity and negligible page padding, the crossover against $b_f$ fallback bytes per row per layer is approximately

$$
C^*\approx\frac{[L(S+1024)+T]b_{16}+F}{L(b_f-Ha')},\qquad b_f>Ha'.
$$

Tiled scratch scales with the submitted batch and ring allowance. Native indexers and QSA caches need additional storage. Use the model’s fit calculation for an actual allocation decision.

## 2. Implementation and lifecycle

### 2.1 Source files

| File | Responsibility |
| --- | --- |
| `src/kernels/fold_kv.cuh` | Page geometry, Lloyd–Max codebooks, H32 and Wave64 reductions |
| `src/kernels/fold_kv.h` | Cache interface, layout descriptors, tile reader and allocation estimates |
| `src/kernels/fold_kv.hip` | Packing, calibration, scoring, refinement, residuals, split attention, QSA and rewind |
| `src/kernels/fold_rank.inc` | Standardization, exact ranking and per-head quotas |
| `src/kernels/fold_prefill.inc` | Causal and indexed tile loops |
| `src/core/fit.cpp` | Model memory estimates and cache routing |

### 2.2 Strided layout, prefill and decode

`FoldKvLayout` records row and head strides in FP16 elements. The offset for channel $j$ of head $h$ at physical row $r$ is $r\,s_{row}+h\,s_{head}+j$. At decode, write the new KV pair to `fold_hot_slot` after preparing the ring. Shared attention uses the per-head page selection in section 1. Native indexers supply their own positions.

`begin_prefill` copies sinks and the hot tail into batch scratch. Append current rows at `tile.prefix`. The tile reader uses the layer’s logical positions for causality and maps historical rows to either the packed archive or the compact FP16 slice. Call `ingest_prefill` after attention. Wait before reusing shared buffers. Before a single-token write, call `prepare_ring` to restore archived rows if the conversation was shortened. Scratch grows with the largest submitted batch plus the ring allowance. Rewind recovers previously quantized rows. A partial archived page can retain quantization error from its original page fit. Replay from an earlier complete page when the application requires a fresh prefix fit.

The generic kernel shares a 32-key tile among 64 queries. Cascade uses its own PF2 layout. NemoChonk retains native indexed positions and reads two 128-channel slices for a 256-channel key. Qwen4 retains its block cache. A per-layer HIP event protects QSA writes and reads. The next group's index scores can run during unpack because they use separate storage from the selected block IDs.

### 2.3 Backend integration matrix

| Backend | Source Files | Folded Layers | Layout (`row_stride`, `head_stride`) | Radar | Native Fallback Modes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5 / Qwen3.8** | `src/models/qwen3.8-27b/qwen35.hip` | Full attention layers (`!is_recr`, trunk) | Token-major `(Hkv*d, d)` | Enabled (`d=256`, partial RoPE `rope_dims=64`) | `f16`, `q8_0`, `tq4` (`hd=256, gqa<=8`) |
| **Muse Glimmer 1.5** | `src/models/muse-glimmer/glimmer.hip` | Global NoPE layers (`!is_swa`) | Token-major `(Hkv*d, d)` | Enabled (`d=128`, NoPE `rope_dims=0`) | `f16`, `q8_0`, `f16-q8_0` |
| **Flint** | `src/models/flint/flint.hip` | Full NoPE layers (`!swa && !rope`) | Head-major `(d, rows*d)` | Enabled (`d=128/256`, NoPE, learned `d_sink`) | `f16` |
| **Nemotron-Cascade-3** | `src/models/nemotron-cascade3/cascade.hip` | 6 NoPE attention layers (`Hkv=2, G=16`) | Interleaved `(512, 128)` | Enabled (`d=128`, NoPE) | `f16` |
| **NemoChonk** | `src/models/nemochonk/nemochonk.hip` | 8 indexed MQA layers (`d=256` split as `2 x 128`) | Token-major `(d, 128)` | Disabled (`skip_radar=true`, fused `indexed_mqa_decode`) | `f16` |
| **Qwen4 (QSA)** | `src/models/qwen4-35b-a3b/qwen4_qsa.inc` | 10 QSA attention layers (`H=16, Hkv=2, d=256`) | In-VRAM QSA Fold-KV archive (`4096` ring + `8192` block cache) | Native QSA pooled indexer (`rope_dims=64`) | `f16`, `q8_0`, `tq4` for supported geometry |
| **Inkling 2 Mini** | `src/models/inkling-2-mini/inkling.hip` | 8 looped full-attention visits (blocks `5, 11, 17, 23`) | Head-major `(d, rows*d)` (`Hkv=8, G=3, d=128`) | Enabled (`d=128`, NoPE `rope_dims=0`) | `f16`, `q8_0` |

## 3. Routing and controls

Ruby compares Fold storage with the backend’s supported fallback. Choose a fallback with `--fallback-kv` or `G9_FOLD_FALLBACK_KV`. The available formats are `f16`, `q8_0`, `tq4` and `f16-q8_0`, subject to the backend. Unsupported choices resolve to FP16. The shared routing check requires more than one eligible layer, a context larger than the hot ring and lower estimated memory use. Qwen4 uses its own QSA estimate. The KLD runner sets `G9_FOLD_FORCE=1` for Fold unless explicitly overridden.

| Control | Default | Effect |
| --- | --- | --- |
| `G9_FOLD_FORCE` | 0 | Set 1 to override the memory crossover check. |
| `G9_FOLD_FALLBACK_KV` | f16 | Choose an engine-supported cache format when Fold uses more memory. |
| `G9_FOLD_H32` | 1 | Apply the order-32 Hadamard transform. |
| `G9_FOLD_SPREAD` | 1 | Account for variation inside each radar sub-block. |
| `G9_FOLD_STRIDE` | 1 | Reuse selections across consecutive steps with unchanged page count. |
| `G9_FOLD_KMIN`, `G9_FOLD_KMAX` | 24, 192 | Set lower and upper limits. An explicit smaller upper limit also lowers the minimum. |
| `G9_FOLD_VALUE_BITS` | 3 | Set 2 to use two-bit values. Keys use three bits. |
| `G9_FOLD_REFINE_PAIR` | 0.5 | Set the weight of adjacent-token scoring during refinement. |
| `G9_FOLD_REFINE_K` | automatic | Use -1 for automatic selection or a positive count up to 256. Zero disables refinement. |
| `G9_FOLD_RESIDUAL` | 1 | Zero omits residual bins for comparison. |
| `G9_FOLD_COLD_K_GAIN` | 1.0177 | Adjust K residual scaling. |
| `G9_FOLD_ASYNC_INGEST` | 1 | Zero keeps ingest and QSA transfers on the caller stream. |
| `G9_FOLD_PF_SLIM` | 0 | Set 1 to enable optional hidden-state pruning during eligible Fold prefill passes. |
| `G9_FOLD_PF_SLIM_KEEP` | 0.50 | Target fraction of 64-row blocks to retain. Ruby clamps it to 0.15–0.95. |
| `G9_FOLD_PF_SLIM_LAYER` | `max(1, floor(depth/4))` | Zero-based start index. Ruby counts all layers, or visits for Inkling. For depth greater than one, Ruby clamps an explicit index to 1 through `depth - 1`. |
| `G9_CASCADE_PF2` | 1 | Zero uses the general tiled Fold path for Cascade. |

### 3.1 Optional SlimInfer pruning

**Leave `G9_FOLD_PF_SLIM=0` when every prompt row must reach every layer.** With pruning enabled, Ruby can compact the current chunk once, before the selected layer or visit. Earlier layers process the full chunk. The selected layer and later layers process only the retained rows and advance their own past counts by that length. The input prompt still advances by the original chunk length. Pruned rows have no KV entries in those later layers, so decode residuals cannot recover them.

The helper skips chunks shorter than 256 rows. It divides an eligible chunk into 64-row blocks and scores each by the mean squared activation across its rows and channels, including a pending residual when supplied. It always keeps the final block, including a partial block, and keeps the first block when the chunk starts at position zero. It fills the remaining quota by descending score, then restores chronological order.

For `N` blocks, Ruby rounds `N × KEEP` to the nearest integer, with halves rounded up. It keeps at least three blocks at position zero and at least two elsewhere, up to `N`. For example, a 256-row first chunk with the default ratio keeps 192 rows. A later 256-row chunk keeps 128. If all blocks qualify, the length stays unchanged.

| Fold adapter | Additional conditions for pruning |
| --- | --- |
| Qwen3.5 / Qwen3.8 | No layer split, tensor split, all-logits request, MTP or state capture |
| Muse Glimmer | No tensor split, multi-sequence pass, all-logits request or activation tap |
| Flint | No all-logits request or verification batch |
| Inkling 2 Mini | Single slot, no batched decode, all-logits request or image rows. One block selection applies to all aligned pool buffers. |
| NemoChonk | No draft model attached |
| Cascade-3 | Fold active and batch length at least 256 |

Qwen4 QSA uses its native indexer and does not apply this pruning step. Keep the settings fixed for a cached sequence. When comparing retrieval results, record the three controls and the prefill chunk size because chunk boundaries affect which rows survive.

## 4. Observed Measurements (AMD Instinct MI50 32 GB, `gfx906`)

> **Scope of the measurements.** The tables, charts and failure analysis in sections 4.1–4.10 describe the recorded CI run. Its page budgets, timings, failure modes and causal interpretations belong to that experiment. Sections 1–3 describe the implementation in this checkout.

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

**Fold-KV Sensitivity Assessment (Cliff at 256K / 160 Needles):** Qwen3.8-27B is near-lossless under Fold-KV through `128K` (`0.0 pp` delta at `16K/32K/64K`; `-1.2 pp` at `128K`, `79/80` vs `80/80`) while cutting peak VRAM by `5.3 GB` and accelerating decode by `+27.0%`. Sensitivity appears abruptly at `256K` (`160` needles across `3,775` cold pages), where recall drops `-97.5 pp` (`2.5%` vs `100.0%`). Because `k_eff=[8,16]` exposes at most `1,024` cold tokens per KV head per step, spreading `160` independent needles across `241,810` tokens exceeds the active page budget even though partial RoPE (`rope_dims=64` of `d=256`, `G=6`) keeps radar scoring accurate up to `80` needles.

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

**Fold-KV Sensitivity Assessment (High-Context Decay from 128K+):** Glimmer holds `100.0%` at `16K` and `64K` (`-10.0 pp` at `32K`, `18/20`), then degrades steadily once needle density rises past `64K`: `-13.8 pp` at `128K` (`86.2%` vs `100.0%`), `-60.6 pp` at `256K` (`38.8%` vs `99.4%`), `-97.5 pp` at `512K` (`0.0%` vs `97.5%`), and `-28.8 pp` at `1M` (`15.6%` vs `44.4%`). Its `13` folded global NoPE layers (`rope_dims=0`) have extreme `G=16` GQA fan-out across only `Hkv=2` KV heads (`d=128`), so every missed cold page simultaneously starves `16` query heads, and `k_eff=[8,16]` cannot span `160–640` distributed needles across `3,141–12,729` cold pages.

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

**Fold-KV Sensitivity Assessment (Severe Early Sensitivity from 32K):** Flint v1.1 matches `f16` at `16K` (`10/10`, `0.0 pp`), then drops `-90.0 pp` at `32K` (`10.0%` vs `100.0%`, `2/20`) and `-60.0 pp` at `64K` (`15.0%` vs `75.0%`, `6/40`), with a partial recovery at `128K` (`68.8%` vs `100.0%`, `-31.2 pp`, `55/80`) before both modes collapse at `256K` (`1.2%` vs `0.0%`). Flint combines `14` full NoPE layers (`rope_dims=0`, `Hkv=4, G=8, d=128`) with learned per-head attention sink logits (`d_sink`), making softmax mass allocation between `d_sink` and pruned KIVI-3 cold pages acutely sensitive to cold-key quantization variance and page-selection misses.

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

**Fold-KV Sensitivity Assessment (Most Sensitive — Immediate Collapse at 16K):** Cascade-3 exhibits the steepest Fold-KV recall degradation of all 7 backends: `-60.0 pp` already at `16K` (`20.0%` vs `80.0%`), `-55.0 pp` at `32K` (`5.0%` vs `60.0%`), `-80.0 pp` at `64K` (`0.0%` vs `80.0%`), `-81.2 pp` at `128K` (`0.0%` vs `81.2%`), and `-40.0 pp` at `256K` (`0.6%` vs `40.6%`), while both modes saturate near `0%` at `512K–1M`. Two architectural factors compound here: only `6` NoPE attention layers (`rope_dims=0`) carry all exact long-range retrieval across a 52-layer Mamba2/MoE hybrid, and each layer has `G=16` GQA fan-out over just `Hkv=2` KV heads (`d=128`), leaving zero layer-level redundancy when radar pruning or 3-bit quantization perturbs attention logits. Under `fold_baseline` (`G9_CASCADE_PF2=0`), prefill also regresses `-9.1%` to `-35.4%` (`+53.9 min` at `1M`), which is the primary target of the `feat/kv-fold-prefill` optimizations.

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

**Fold-KV Sensitivity Assessment (Non-Monotonic Looped-Attention Sensitivity):** Inkling holds near-parity through `64K` (`100.0%` at `16K/32K`; `-5.0 pp` at `64K`, `38/40`), suffers an isolated dip at `128K` (`-85.0 pp`, `15.0%` vs `100.0%`, `12/80`), rebounds strongly at `256K` (`-6.9 pp`, `92.5%` vs `99.4%`, `148/160`), and collapses at `512K` (`-97.5 pp`, `0.6%` vs `98.1%`) and `1M` (`0.8%`, where `f16` OOMs). Because Inkling loops `4` weight-shared full NoPE attention blocks twice (`8` visits, `Hkv=8, G=3, d=128, rope_dims=0`), radar pruning and 3-bit KIVI quantization errors feed back across recurrent loop iterations, causing sharp regime transitions when page selection misses a subset of needle blocks.

### 4.8 Cross-Model Fold-KV Sensitivity Summary
Ranked from most sensitive to least sensitive based on NIAH recall delta (`fold_baseline` vs `f16`) across the `16K`–`1M` stepped sweep:

| Model | Sensitivity Tier | Folded Arch (`L`, `Hkv`, `G`, `rope_dims`) | First Recall Drop (`>5 pp`) | Peak Recall Delta vs `f16` | Primary Mechanism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cascade-3** | **Severe (Immediate)** | `6` NoPE, `Hkv=2, G=16, r=0` | `16K` (`-60.0 pp`) | `-81.2 pp` (`128K`) | Only 6 attention layers + `G=16` fan-out; zero layer redundancy |
| **Flint v1.1** | **High (Early)** | `14` NoPE, `Hkv=4, G=8, r=0` + `d_sink` | `32K` (`-90.0 pp`) | `-90.0 pp` (`32K`) | Learned `d_sink` logit competition against quantized/pruned cold pages |
| **Inkling-2-Mini** | **Moderate–High (Non-Monotonic)** | `8` looped NoPE, `Hkv=8, G=3, r=0` | `128K` (`-85.0 pp`) | `-97.5 pp` (`512K`) | Error compounding across looped weight-shared attention visits |
| **Muse-Glimmer** | **Moderate–High (Long-Ctx)** | `13` NoPE, `Hkv=2, G=16, r=0` | `32K` (`-10.0 pp`) | `-97.5 pp` (`512K`) | `G=16` fan-out on `Hkv=2`; `160–640` needles exceed `k_eff=[8,16]` |
| **Qwen3.8-27B** | **Low–Moderate (256K Cliff)** | `16` partial-RoPE, `Hkv=4, G=6, r=64` | `256K` (`-97.5 pp`) | `-97.5 pp` (`256K`) | Near-lossless to `128K` (`-1.2 pp`); `160` needles exceed `k_eff<=16` |
| **NemoChonk** | **Minimal (Native Indexer)** | `8` indexed MQA, `skip_radar=true` | `256K` (1-tok EOS) | `+0.3 pp` (`512K`) | Native FP16 sparse indexer handles retrieval; KIVI-3 payload only |
| **Qwen4 (QSA)** | **Minimal (Native QSA)** | `10` QSA, `Hkv=2, G=8, r=64` | None (`0.0 pp` to `256K`) | `0.0 pp` (`16K–256K`) | Native QSA pooled indexer; `fold` survives `1M` where `f16` OOMs |

### 4.9 CI Sweep Wall-Clock & Time-Sink Analysis (`CI run 52921033388`)
Full wall-clock accounting for the 7-model stepped sweep (`gpu-fold-kv-max-ctx-sweep.yml`, job `163840931271`, `2026-12-31T07:08:17Z` → `2027-01-01T00:25:52Z`, **17.29 h / 62,255 s** on dual 178 W MI50s):

- **Critical-path compute (`sum max(t_f16, t_fold)`)**: **16.37 h (58,922 s) — 94.6%** of total wall time
  - **Prefill**: **15.11 h (54,406 s) — 87.4%** of total wall time (`92.3%` of compute)
  - **Decode**: **1.25 h (4,516 s) — 7.3%** of total wall time (`7.7%` of compute)
- **Non-compute overhead** (CMake/Ninja/ccache build, `kv-fold-gfx906` ctest, 86 NVMe model loads, prompt generation, NIAH scoring, OOM exits, artifact upload): **55.5 min (3,333 s) — 5.4%** (~38–40 s per step pair; CMake+ccache build takes only seconds)
- **Single-GPU idle / straggler waste (`sum |t_f16 - t_fold|`)**: **4.40 h (15,838 s)** where one MI50 sat completely idle waiting at the per-step `wait` barrier

#### By Model (Critical-Path Time)
| Model | Critical-Path Time | Share of Job | Prefill / Decode | Idle GPU Wait |
| :--- | :---: | :---: | :---: | :---: |
| `glimmer` | **5.65 h** | `32.7%` | `5.29 h` (`93.8%`) / `21.1 m` (`6.2%`) | `6.7 m` |
| `inkling` | **3.97 h** | `23.0%` | `3.70 h` (`93.2%`) / `16.2 m` (`6.8%`) | **`162.0 m` (`2.70 h`)** |
| `cascade3` | **3.60 h** | `20.8%` | `3.49 h` (`96.9%`) / `6.7 m` (`3.1%`) | **`59.7 m` (`1.00 h`)** |
| `qwen38` | `1.09 h` | `6.3%` | `1.00 h` (`91.4%`) / `5.6 m` (`8.6%`) | `2.7 m` |
| `nemochonk` | `1.04 h` | `6.0%` | `0.85 h` (`81.0%`) / `11.9 m` (`19.0%`) | `4.9 m` |
| `qwen4` | `0.75 h` | `4.4%` | `0.57 h` (`75.7%`) / `11.0 m` (`24.3%`) | **`27.4 m`** |
| `flint` | `0.26 h` | `1.5%` | `0.21 h` (`82.4%`) / `2.8 m` (`17.6%`) | `0.6 m` |

*(Top 3 models — `glimmer`, `inkling`, `cascade3` — account for **13.22 h / 76.5%** of the entire run.)*

#### By Context Length (Critical-Path Time)
| Context | `16K` | `32K` | `64K` | `128K` | `256K` | `512K` | `1M` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Time** | `0.07 h` | `0.14 h` | `0.31 h` | `0.75 h` | **`2.08 h`** | **`3.53 h`** | **`9.48 h`** |
| **Share** | `0.4%` | `0.8%` | `1.8%` | `4.3%` | `12.0%` | `20.4%` | **`54.8%`** |

*(`512K` + `1M` account for **13.01 h / 75.2%** of the run; `16K`–`128K` combined take **1.27 h / 7.3%**.)*

#### Top Single-Step Time Sinks & Structural Causes
1. **`glimmer @ 1M` (`3.85 h`, `22.2%`)**: `f16` `227.1 m` (`13,041.5 s` pf / `582.9 s` dec) vs `fold` `230.7 m` (`13,073.9 s` pf / `768.3 s` dec; hit `20,992`-token cap).
2. **`inkling @ 1M` (`2.62 h`, `15.1%`)**: `f16` OOMed immediately (`exit=2`), stranding GPU 0 idle for **`2.62 h`** while `fold` ran solo (`9,054.7 s` pf / `373.3 s` dec).
3. **`cascade3 @ 1M` (`2.60 h`, `15.0%`)**: `f16` `111.3 m` (`5,899.6 s` pf / `778.0 s` dec) vs `fold_baseline` `155.9 m` (`9,132.1 s` pf / `223.5 s` dec), stranding GPU 0 idle for **`44.6 m`** due to `G9_CASCADE_PF2=0` (`+53.9 m` prefill overhead; `+12.7 m` at `512K`).
4. **Lockstep dual-GPU barrier**: Synchronous per-step `wait PID_F16; wait PID_FOLD` wasted **4.40 h** of single-GPU compute across OOM mismatches (`inkling @ 1M`, `qwen4 @ 1M`: `25.3 m` idle) and prefill asymmetry (`cascade3 @ 1M/512K`). Switching CI workflows to a dynamic 2-GPU work queue eliminates this idle time (~`2.2 h` wall-time savings).
5. **Runaway decode cap (`N_NEEDLES * 32 + 512`)**: At `1M` (`640` needles), `20,992` max generated tokens caused non-EOS runs (`glimmer @ 1M fold`, `cascade3 @ 1M f16`, `inkling @ 1M fold`, `qwen4 @ 1M fold`) to burn `6–13 min` per run in decode. Tightening the budget to `N_NEEDLES * 18 + 512` (`12,032` tokens at `1M`, well above the highest observed valid `13.4` tok/needle recall) cuts worst-case runaway decode by `~43%`.

### 4.10 Grouped Zone Retrieval Failure Analysis (`CI run 52921033388`)
Mapping every model's printed `Zone <N>: <value>` lines back to their exact prompt-depth quintiles (needles are placed uniformly across `5%–95%` of the prompt) isolates **three distinct failure mechanisms** behind the aggregate NIAH scores:

| Grouped Zone Recall by Prompt Position | Fold-KV Miss Concentration |
| :---: | :---: |
| ![Grouped Zone Recall by Prompt Position](charts/fold_kv_zone_retrieval_aggregate.svg) | ![Fold-KV Miss Concentration](charts/fold_kv_zone_miss_distribution.svg) |
| **Per-Run Positional Recall (Fold-KV)** | **Positional Signature Contrast (KV Decay vs. CoT Cutoff)** |
| ![Per-Run Fold-KV Recall Across Quintiles](charts/fold_kv_zone_retrieval_per_run.svg) | ![Opposite Positional Profiles](charts/fold_kv_failure_modes_contrast.svg) |

#### 1. True Positional Retrieval Decay (Early-to-Mid Prompt Misses)
Across the five clean partial-recall runs where models retrieved from context without hitting an arithmetic cliff or decode-cap cutoff (`qwen38 @ 131K`, `glimmer @ 32K`, `glimmer @ 131K`, `inkling @ 64K`, `inkling @ 262K` — `380` needles total, `76` per quintile), **26 of 28 Fold-KV misses (`92.9%`) occur in the first 60% of the prompt**, while the last 40% retains `97.4%–100.0%` recall:

| Position in Prompt | Native `f16` | Fold-KV | Fold-KV Misses | Share of Misses |
| :--- | :---: | :---: | :---: | :---: |
| **First 20%** (`5%–23%`) | `76/76` (`100.0%`) | `65/76` (`85.5%`) | `11` | `39.3%` |
| **20–40%** (`23%–41%`) | `76/76` (`100.0%`) | `67/76` (`88.2%`) | `9` | `32.1%` |
| **40–60%** (`41%–59%`) | `76/76` (`100.0%`) | `70/76` (`92.1%`) | `6` | `21.4%` |
| **60–80%** (`59%–77%`) | `76/76` (`100.0%`) | `76/76` (`100.0%`) | `0` | `0.0%` |
| **Last 20%** (`77%–95%`) | `75/76` (`98.7%`) | `74/76` (`97.4%`) | `2` | `7.1%` |

Representative per-run quintile breakdowns:

| Position in Prompt | `glimmer @ 131K` (`f16` / `fold`) | `glimmer @ 131K` Missed Zones (`fold`) | `inkling @ 262K` (`f16` / `fold`) | `inkling @ 262K` Missed Zones (`fold`) |
| :--- | :---: | :--- | :---: | :--- |
| **First 20%** | `16/16` / `11/16` | `143, 156, 211, 238, 252` | `32/32` / `29/32` | `162, 176, 231` |
| **20–40%** | `16/16` / `12/16` | `279, 293, 307, 334` | `32/32` / `28/32` | `681, 708, 913, 927` |
| **40–60%** | `16/16` / `14/16` | `498, 634` | `32/32` / `28/32` | `1022, 1186, 1213, 1282` |
| **60–80%** | `16/16` / `16/16` | — | `32/32` / `32/32` | — |
| **Last 20%** | `16/16` / `16/16` | — | `31/32` / `31/32` | `2223` (`f16` missed `2182`) |

- `qwen38 @ 131K` (`79/80` Fold-KV): single miss (`Zone 75`) falls in the **First 20%**.
- `inkling @ 64K` (`38/40` Fold-KV): both misses (`Zones 44, 126`) fall in the **First 20%** (`6/8`), with `32/32` across `20%–100%`.
- `cascade3` (`16K–131K` native `f16`): even native `f16` degrades predominantly in the **First 20%** (`131K` garbles `Zones 61–156`, then recovers to near-`100%` across `20%–100%`).
- **Root cause**: Cold-page top-$k$ radar routing (`k_eff=[8,16]`) under-selects the earliest archived pages when competing against hundreds of cold pages, whereas later zones benefit from proximity to the FP16 hot ring and stronger radar scores.

#### 2. Linear-Extrapolation Drift (Explains `0%–15%` Cliff Runs)
Because `make_niah_prompt` generates coefficients linearly (`coeff(z) = 1000 + 17 * z`), models explicitly spot the formula (e.g., `glimmer @ 32K f16` verifies `value = 1000 + 17 * zone` in its CoT) and extrapolate sequentially rather than attending back to every cold page. Once Fold-KV perturbs one initial anchor or step delta, **every subsequent line drifts off regardless of prompt position**:
- **`qwen38 @ 262K` Fold-KV (`4/160`)**: nails `Zone 122: 3074`, then steps `+126` per line (`3200, 3326, 3452...`) through `Zone 5556`.
- **`glimmer @ 262K` Fold-KV (`62/160`)**: drifts by `±17/34` between round zone numbers and re-anchors at `1500, 1650, 1800, 1950`, artificially inflating misses in the last 40%.
- **`glimmer @ 524K` Fold-KV (`0/320`)**: starts at wrong anchor `Zone 243: 8395` and steps `+17` per line for the remainder of the output.
- **`glimmer @ 1M` (`f16` `284/640`, Fold-KV `100/640`)**: `f16` recalls nearly `100%` of the first `~45%` (`Zones 486–4540`) before drifting by `+17` from `Zone 4554` onward (`0%` in the last 40%); Fold-KV gets scattered hits in the first `35%`, then loops at `Zone 8540`.
- **`inkling @ 131K/524K/1M` Fold-KV (`12/80`, `2/320`, `5/640`)** and **`cascade3` Fold-KV (`16K–262K`)**: anchor on 1–2 early zones, then hallucinate a constant wrong delta (`+71/+102`, `+170`, `+125/+290`).

#### 3. CoT Decode-Budget Exhaustion (False Tail Failure on `flint`)
`flint` derives `1000 + 17 * z` inside `<think>` tokens and computes each zone in ascending order. When it exhausts `run_gen`, the positional profile is the **exact inverse** of KV retrieval decay (`100%` early → `0%` late):

| Position in Prompt | `flint @ 64K` (`f16`, `30/40`) | `flint @ 131K` (`fold_baseline`, `55/80`) |
| :--- | :---: | :---: |
| **First 20%** | `8/8` (`100%`) | `16/16` (`100%`) |
| **20–40%** | `8/8` (`100%`) | `16/16` (`100%`) |
| **40–60%** | `8/8` (`100%`) | `16/16` (`100%`) |
| **60–80%** | `6/8` (`75%`, cut off at `Zone 440`) | `7/16` (`44%`, cut off at `Zone 812`) |
| **Last 20%** | `0/8` (`0%`) | `0/16` (`0%`) |

At `32K` (`2/20`), `64K` (`6/40`), and `262K` (`2/160`) Fold-KV, `flint` exhausts its decode budget enumerating sections or looping inside `<think>` before emitting the answer list.

#### Benchmark Design Takeaway
Replacing `coeff = 1000 + i * 17` in `make_niah_prompt` with a deterministic pseudo-random per-zone value (e.g., `10000 + ((i * 7919 + 104729) % 89999)`) eliminates both arithmetic shortcutting and cascading drift, ensuring future sweeps measure pure positional KV retrieval across all 5 quintiles.

---

### 4.11 Additional recorded measurements

On one 32 GiB MI50 with host HIP 7.1, the 262,144-row synthetic test passed at all five depths. The maximum relative L2 error was 0.00460 against a 0.15 threshold. This measures the output vector of one query head with a strong, repeated needle. It does not measure text recall.

NemoChonk UD-IQ2_XXS allocated 1,048,576 context rows, eight Fold archives and a 1,980,733,448-byte prompt workspace. A 5,117-token prompt completed with 1,024-token batches.

With the indexer scratch capped at 64 MiB in `da53a86`, the same pack processed **1,048,436 real prompt tokens** at the 1,048,576 limit in 8,338.362 s on one MI50. Peak device use was 33,495,642,112 bytes. The greedy 24-token continuation took 13.136 s and began with the correct key `ORANGE`, then repeated the question and answer. This single-key check is separate from the multi-needle results in section 4.2. The earlier unbounded run failed when an 860 MiB allocation exceeded 820 MiB free.

The earlier guide also reported a 0.1%–1.3% prefill difference from FP16 at 16K–32K on Qwen3.8, Glimmer and Flint, a 1.68×–2.30× Cascade-3 prefill speedup, and 15%–22% faster decode through 128K. These figures came from separate observations. They are not guarantees for the tiled kernels.

## 5. Limits and trade-offs

### 5.1 Backend limits

- Use a single slot for the measured setup. Glimmer requires one slot and disables graph capture and pipeline mode with Fold. Inkling enables Fold only with one slot and more than one full visit. Qwen excludes the reader path. Check the actual selected cache in the log before comparing serving configurations.
- Flint, Inkling, Cascade and NemoChonk exclude Fold from their normal decode graph paths. NemoChonk requires `--mtp-file none` when Fold is active.
- Ruby’s shared decoder returns control to dense attention for $M\le8$. With the default geometry, shared sparse decode starts at 773 rows. The first packed page at 261 rows does not imply sparse decode is active.
- The archive supports widths divisible by 64 through 256. Ruby’s generic tiled prefill supports 128 and 256 channels. The shared decoder instantiates $G\in\{1,2,3,4,5,6,7,8,12,16\}$. NemoChonk splits a 256-channel indexed key into two 128-channel archive slices.

### 5.2 Quality limits

Three-bit quantization is lossy. A selected page still uses reconstructed keys and values. A finite shortlist can miss important tokens, especially when several heads compete for different pages. Residual bins retain counts, but within-bin correlations and individual relative biases are lost. The optional retrieval stride reuses a selection across consecutive positions and can miss a changing query. Rewinding into a packed page cannot recover its original FP16 values.

The measured sweep reached 95%–100% recall in several moderate-context cases. Dense multi-needle prompts exposed large differences between backends. At 512K, NemoChonk scored 314/320 with Fold and 313/320 with FP16. See section 4 for early stops and output limits that can also affect recall.

### 5.3 Performance and memory limits

- The radar scans $4M$ sub-blocks per KV head. The default residual also reads unselected page means. A sublinear unfolded budget still requires linear scans.
- Tiling bounds temporary KV storage. Full causal prefill still performs quadratic attention work across a prompt. Allocator overhead, repeated tile reads and indexer work affect observed throughput.
- NemoChonk keeps FP16 indexer keys. The recorded whole-cache compression was about 2.1× even though a three-bit archive slice alone approaches 4×. QSA also reserves a ring, cache slots and index storage.
- An allocated context, a synthetic uniform-logit test and a real multi-needle prompt answer different questions. Record actual prompt length, decode cap, model, cache choice and hardware with each result.

## 6. Attributions

The following sources informed the design and the measured experiments. The implementation details in section 1 specify the equations in use.

- **Coherence LLM v1.4 (`project-89/coherence-llm`) & Coherence Lattice (`project-89/coherence-lattice`)** — [github.com/project-89/coherence-llm](https://github.com/project-89/coherence-llm), [github.com/project-89/coherence-lattice](https://github.com/project-89/coherence-lattice)
  - Hot/cold partitioning, low-frequency retrieval and adjacent-token scoring.
- **Flat Inference v7.1** — S. Fourdrinier, *"Flat Inference: Breaking Out of the Box"* ([github.com/sfourdrinier/flat-inference](https://github.com/sfourdrinier/flat-inference), Dec 2026)
  - Normalized Hadamard rotation and the spread term in radar scoring.
- **HorizonKV** — A. Hart, *"HorizonKV Technical Report"* ([github.com/ashhart/HKV](https://github.com/ashhart/HKV))
  - Value moments for omitted attention blocks, adapted to dyadic bins of reconstructed rows.
- **RetrievalAttention / RetroInferV2** — Microsoft Research ([github.com/microsoft/RetrievalAttention](https://github.com/microsoft/RetrievalAttention))
  - Indexed retrieval and fused attention over selected compressed keys.
- **StrideKV** — iPPLab ([github.com/iPPLab/StrideKV](https://github.com/iPPLab/StrideKV))
  - Reuse of page rankings across consecutive decode steps.
- **PhaseAttn v3.0 / v6–v7** — J. Jackson, *"PhaseAttn: Co-Rotating Pre-RoPE Gauge Framing & Spherical Lattice KV Compression for Native 1M-Context LLMs"* ([github.com/jacksonjp0311-gif/phase-attn](https://github.com/jacksonjp0311-gif/phase-attn))
  - Pre-RoPE key encoding, carrier removal, Gaussian codebooks and asymmetric key/value precision.
- **Lloyd-Max Scalar Quantization** — J. Max, *"Quantizing for Minimum Distortion"* (IRE Trans. Inf. Theory, 1960); S. Lloyd (1982)
  - Gaussian scalar quantizer levels and decision thresholds.
- **KIVI** — Z. Liu et al., *"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"* (ICML 2024)
  - Per-channel keys and grouped per-token values.
- **StreamingLLM / Attention Sinks** — G. Xiao et al., *"Efficient Streaming Language Models with Attention Sinks"* (ICLR 2024)
  - Pinned sink rows and a recent hot window.
- **FlashPrefill V2** ([arXiv:2608.19758](https://arxiv.org/abs/2608.19758), Aug 2026)
  - Block selection and summaries studied in the prefill experiments.
- **XAttention** — R. Xu et al., *"XAttention: Block Sparse Attention with Antidiagonal Scoring"* (ICML 2025, [arXiv:2503.16428](https://arxiv.org/abs/2503.16428))
  - Strided query probes in the recorded prefill experiments.
- **Prism** (ICML 2026, [arXiv:2602.08426](https://arxiv.org/abs/2602.08426))
  - Spectral energy calibration in the recorded prefill experiments.
- **SpargeAttn** — J. Zhang et al., *"SpargeAttn: Accurate Sparse Attention Accelerating Any Model Inference"* (ICML 2025, [arXiv:2502.18137](https://arxiv.org/abs/2502.18137))
  - Sub-block variation and attention tile scheduling.
- **SageAttention / SageAttention2** — J. Zhang et al. (ICLR/ICML 2025, [arXiv:2410.02367](https://arxiv.org/abs/2410.02367), [arXiv:2411.10958](https://arxiv.org/abs/2411.10958))
  - Channel centering for INT8 dot products.
- **FlashDecoding** — T. Dao et al., *"Flash-Decoding for Long-Context Inference"* (2023)
  - Parallel attention splits and online log-sum-exp reduction.
- **SlimInfer** ([arXiv:2508.06447](https://arxiv.org/abs/2508.06447))
  - Optional activation-energy pruning of 64-token hidden-state blocks.

## 7. Reproduce the checks

Run on a configured gfx906 build with one idle MI50.

```sh
cmake --build build --target g9-fold-kv-test g9-fold-kv-regression g9-kld
build/bin/g9-fold-kv-regression --long
G9_FOLD_VALUE_BITS=2 build/bin/g9-fold-kv-regression
build/bin/g9-fold-kv-test 4096
build/bin/g9-fold-kv-test 32768
G9_FOLD_KMIN=192 build/bin/g9-fold-kv-test 32768
for percent in 10 30 50 70 90; do
    build/bin/g9-fold-kv-test 262144 "$percent"
done
build/bin/g9-kld MODEL.gguf BASE.kldbase --kv fold --prefill --chunks 1
```

The long synthetic case checks residual mass with uniform logits over 1,048,576 rows. The direct prefill tests compare against attention on the decoded archive, including gates, sink logits and relative bias. The percentile argument places an eight-row synthetic needle at that depth and checks the first query head against a dense FP16 reference. The KLD runner compares a model with a reference score file. Measure long-prompt retrieval and end-to-end throughput separately.

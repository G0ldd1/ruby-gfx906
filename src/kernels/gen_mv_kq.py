#!/usr/bin/env python3
"""Regenerate the dense v4 Q4_K / Q5_K readers in mv_kq.hip (next to this file). No HIP tools needed.

One wave owns 64 rows and every SG-th superblock of them. A superblock is four pairs of 32-weight blocks; the sums run
superblock, pair, word k, as vec_dot_q4_K_q8_1 / vec_dot_q5_K_q8_1 in k_mv_q8, so each row gets the same float bits.
What is cheaper here (every step exact, or rounded once at the same place):
  - weights are decoded once for all columns, loaded ahead into registers that are already used up;
  - scale * d is exact in fp32 (6 + 11 bits), so no 32-bit integer multiply;
  - the sums of the activation bytes are the same for all rows: 64 of them in one vector, read back by v_readlane;
  - v_mad_f32 / v_mac_f32 round the product, then the sum (GCN3 / Vega ISA: "same result as ADD after MUL"). They flush
    subnormals, which cannot arise: every value here is a multiple of 2^-48.
"""
from pathlib import Path

VMAX = 64          # 4 waves a SIMD: two 8-wave groups a CU
SMAX = 90


class Gen:
    def __init__(self, q5, nt):
        self.q5, self.nt, self.o, self.out, self.unused = q5, nt, [], [], []
        self.gp = 4 if nt <= 2 else 2           # pairs a table of activation sums
        self.nq = 11 if q5 else 9               # 16-byte quads a superblock
        self.qs = 3 if q5 else 1                # first quad of the codes
        self.rot = nt == 1 or not q5            # four pair buffers, the one used last is scratch; else two + scratch
        self.n = 0
        r = self.reg
        self.H = r(4)
        self.QH = r(8) if q5 else None
        self.B = [r(8) for _ in range(4 if self.rot else 3)]
        self.sc, self.m = r(2), r(2)
        self.dF, self.dmF = r(1), r(1)
        self.u0, self.u1, self.ds, self.T = r(1), r(1), r(1), r(1)
        self.S, self.D, self.t = r(nt), r(2), r(2)
        self.nv = self.n
        assert self.nv + 3 + nt <= VMAX, (q5, nt, self.nv)   # + lane16, off1, off2 and the sums (compiler's registers)

    def reg(self, n):
        self.n += n
        return self.n - n

    def e(self, *l):
        self.o.extend(l)

    # ---- vector loads return in order: wait until at most the younger ones are open
    def vload(self, tag, *lines):
        self.e(*lines)
        self.out.append(tag)
        self.unused.append(tag)

    def vwait(self, *tags):
        self.unused = [t for t in self.unused if t not in tags]
        n = max((self.out.index(t) + 1 for t in tags if t in self.out), default=0)
        if n:
            del self.out[:n]
            self.e(f"s_waitcnt vmcnt({len(self.out)})")

    def quad(self, tag, q, reg):
        base, off = ("s[76:77]", 1024 * q - 4096) if q < 8 else ("s[78:79]", 1024 * q - 12288)
        self.vload(tag, f"global_load_dwordx4 v[{reg}:{reg+3}], %[l16], {base}" + (f" offset:{off}" if off else "") + " glc slc")

    def buf(self, p):
        return self.B[p % 4 if self.rot else p % 2]

    def spare(self, p):
        return self.B[(p + 3) % 4 if self.rot else 2]

    def load_pair(self, p):
        q = self.qs + 2 * p
        self.quad(("P", p, 0), q, self.buf(p))
        self.quad(("P", p, 1), q + 1, self.buf(p) + 4)

    def load_head(self):
        self.quad("H", 0, self.H)
        if self.q5:
            self.quad("Q0", 1, self.QH)
            self.quad("Q1", 2, self.QH + 4)

    def load_sums(self, g):
        o = 72 * g * self.gp
        self.vload(("T", g, 0), f"global_load_dword v{self.u0}, %[o1], s[80:81] offset:{o+4}")
        self.vload(("T", g, 1), f"global_load_dword v{self.u1}, %[o1], s[80:81] offset:{o+20}")
        self.vload(("T", g, 2), f"global_load_dword v{self.ds}, %[o2], s[80:81]" + (f" offset:{o}" if o else ""))

    def load_y(self, p, c, last):
        """the 18 words of blocks 2p, 2p + 1 of column c, then move on to the unit after it"""
        a = 36 if (p * self.nt + c) % 2 == 0 else 56
        self.e(f"s_load_dwordx16 s[{a}:{a+15}], %[y], s74", "s_add_u32 s75, s74, 64", f"s_load_dwordx2 s[{a+16}:{a+17}], %[y], s75")
        self.e("s_add_u32 s74, s74, " + ("%[cs]" if c + 1 < self.nt else "s86" if p < 3 else "s87"))

    def body(self, last):
        nt, e = self.nt, self.e
        H, t0, t1 = self.H, self.t, self.t + 1
        moved = False

        def nxt():   # pointers to the next superblock, before its first load
            nonlocal moved
            if not moved:
                e("s_add_u32 s76, s76, s88", "s_addc_u32 s77, s77, 0", "s_add_u32 s78, s78, s88", "s_addc_u32 s79, s79, 0")
                moved = True

        for p in range(4):
            if p == 0:   # scales and mins of all 8 blocks as bytes: H1 / H2 blocks 0..3, H3 / H0 blocks 4..7
                self.vwait("H")
                e(f"v_cvt_f32_f16_e32 v{self.dF}, v{H}",
                  f"v_cvt_f32_f16_sdwa v{self.dmF}, v{H} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
                  f"v_lshrrev_b32_e32 v{t0}, 2, v{H+1}", f"v_lshrrev_b32_e32 v{t1}, 2, v{H+2}",
                  f"v_and_b32_e32 v{t0}, 0x30303030, v{t0}", f"v_and_b32_e32 v{t1}, 0x30303030, v{t1}",
                  f"v_and_b32_e32 v{H+1}, 0x3f3f3f3f, v{H+1}", f"v_and_b32_e32 v{H+2}, 0x3f3f3f3f, v{H+2}",
                  f"v_lshrrev_b32_e32 v{H}, 4, v{H+3}",
                  f"v_and_or_b32 v{H+3}, v{H+3}, s82, v{t0}", f"v_and_or_b32 v{H}, v{H}, s82, v{t1}")
            if p % self.gp == 0:   # 64 sums: d * (4 activation bytes at k + 4 at k + 4), exact
                g = p // self.gp
                self.vwait(("T", g, 0), ("T", g, 1), ("T", g, 2))
                e(f"v_dot4_i32_i8 v{self.u0}, s84, v{self.u0}, 0", f"v_dot4_i32_i8 v{self.u0}, s84, v{self.u1}, v{self.u0}",
                  f"v_cvt_f32_i32_e32 v{self.u0}, v{self.u0}",
                  f"v_fma_mix_f32 v{self.T}, v{self.ds}, v{self.u0}, neg(0) op_sel_hi:[1,0,0]")
                if p + self.gp < 4:
                    self.load_sums(g + 1)
                elif not last:
                    e("s_add_u32 s80, s80, s89", "s_addc_u32 s81, s81, 0")
                    self.load_sums(0)
            for i in range(2):
                b = 2 * (p % 2) + i
                e(f"v_cvt_f32_ubyte{b}_e32 v{self.sc+i}, v{H+1 if p < 2 else H+3}", f"v_cvt_f32_ubyte{b}_e32 v{self.m+i}, v{H+2 if p < 2 else H}")
            # codes of block 2p (low nibbles) in place, of 2p + 1 in the scratch buffer
            R, X = self.buf(p), self.spare(p)
            self.vwait(("P", p, 0), ("P", p, 1), "Q0", "Q1")
            for r in range(8):
                e(f"v_lshrrev_b32_e32 v{X+r}, 4, v{R+r}")
                if not self.q5:
                    e(f"v_and_b32_e32 v{X+r}, s82, v{X+r}", f"v_and_b32_e32 v{R+r}, s82, v{R+r}")
                    continue
                for dst, sh in ((X, 3 - 2 * p), (R, 4 - 2 * p)):   # bit 2p + i of qh to bit 4 of each byte
                    h = t0
                    if sh > 0: e(f"v_lshlrev_b32_e32 v{t0}, {sh}, v{self.QH+r}")
                    elif sh < 0: e(f"v_lshrrev_b32_e32 v{t0}, {-sh}, v{self.QH+r}")
                    else: h = self.QH + r
                    e(f"v_bfi_b32 v{dst+r}, s82, v{dst+r}, v{h}", f"v_and_b32_e32 v{dst+r}, s83, v{dst+r}")
            if p == 3 and not last:   # the head is used up
                nxt()
                self.load_head()
            for c in range(nt):
                a = 36 if (p * nt + c) % 2 == 0 else 56
                e("s_waitcnt lgkmcnt(0)")
                if not (last and p == 3 and c == nt - 1):
                    q = p * nt + c + 1
                    self.load_y(q // nt % 4, q % nt, last)
                for i in range(2):
                    e(f"v_fma_mix_f32 v{self.D+i}, s{a+9*i}, v{self.sc+i}, neg(0) op_sel_hi:[1,0,0]")
                for k in range(4):
                    e(f"v_dot4_i32_i8 v{t0}, v{R+k}, s{a+1+k}, 0", f"v_dot4_i32_i8 v{t0}, v{R+4+k}, s{a+5+k}, v{t0}",
                      f"v_dot4_i32_i8 v{t1}, v{X+k}, s{a+10+k}, 0", f"v_dot4_i32_i8 v{t1}, v{X+4+k}, s{a+14+k}, v{t1}",
                      f"v_cvt_f32_i32_e32 v{t0}, v{t0}", f"v_cvt_f32_i32_e32 v{t1}, v{t1}",
                      f"v_mul_f32_e32 v{t0}, v{self.D}, v{t0}", f"v_mac_f32_e32 v{t0}, v{self.D+1}, v{t1}")
                    ln = ((p % self.gp) * nt + c) * 8 + k
                    e(f"v_readlane_b32 s54, v{self.T}, {ln}", f"v_readlane_b32 s55, v{self.T}, {ln+4}",
                      f"v_mul_f32_e32 v{t1}, s54, v{self.m}", f"v_mac_f32_e32 v{t1}, s55, v{self.m+1}",
                      f"v_mul_f32_e32 v{t1}, v{t1}, v{self.dmF}")
                    if p == 0 and k == 0:
                        e(f"v_mad_f32 v{self.S+c}, v{self.dF}, v{t0}, -v{t1}")
                    else:
                        e(f"v_mad_f32 v{t0}, v{self.dF}, v{t0}, -v{t1}", f"v_add_f32_e32 v{self.S+c}, v{self.S+c}, v{t0}")
            # reload: with four buffers the scratch one, else this pair's own
            q = p + 3 if self.rot else p + 2
            if q < 4 or not last:
                if q >= 4:
                    nxt()
                self.load_pair(q % 4)
        for c in range(nt):
            e(f"v_add_f32_e32 %[a{c}], %[a{c}], v{self.S+c}")

    def text(self):
        # what a loop pass loads for the next one is what the prologue must load, in that order. A pass starts from all of them
        # open: some have arrived by the end of a pass, but none of them has by the end of the prologue.
        self.body(False)
        order, self.o, self.out, self.unused = self.unused, [], [], []
        W = 256 * 4 * self.nq
        self.e("s_mov_b32 s82, 0x0f0f0f0f", "s_mov_b32 s83, 0x1f1f1f1f", "s_mov_b32 s84, 0x01010101", "s_mov_b32 s85, %[n]", "s_mov_b32 s74, 0",
               f"s_mul_i32 s86, %[cs], {self.nt-1}", "s_sub_u32 s86, 72, s86", "s_mul_i32 s89, %[sg], 288", "s_add_u32 s87, s86, s89",
               "s_sub_u32 s87, s87, 288", f"s_mul_i32 s88, %[sg], {W}",
               "s_add_u32 s76, %[pl], 4096", "s_addc_u32 s77, %[ph], 0", "s_add_u32 s78, %[pl], 12288", "s_addc_u32 s79, %[ph], 0",
               "s_mov_b64 s[80:81], %[y]")
        self.e(*[f"v_mov_b32_e32 %[a{c}], 0" for c in range(self.nt)])
        self.load_y(0, 0, False)
        done = set()
        for t in order:
            k = t if isinstance(t, str) else t[:2]
            k = "H" if k in ("H", "Q0", "Q1") else k
            if k in done:
                continue
            done.add(k)
            self.load_head() if k == "H" else self.load_pair(k[1]) if k[0] == "P" else self.load_sums(k[1])
        assert self.out == order, (self.out, order)
        self.e("s_cmp_eq_u32 s85, 1", "s_cbranch_scc1 2f", "1:")
        self.body(False)
        assert self.unused == order and self.out == order[len(order)-len(self.out):]
        self.out = list(order)
        self.e("s_sub_u32 s85, s85, 1", "s_cmp_lg_u32 s85, 1", "s_cbranch_scc1 1b", "2:")
        self.body(True)
        assert not self.unused, self.unused
        return self.o


def emit(q5, nt):
    g = Gen(q5, nt)
    lines = g.text()
    clob = ['"memory"', '"scc"'] + [f'"s{i}"' for i in range(36, SMAX)] + [f'"v{i}"' for i in range(g.nv)]
    return (f"template <> __device__ __forceinline__ void kq_wave<{'true' if q5 else 'false'}, {nt}>(const uint8_t * p, const block_q8_1 * y, unsigned n, unsigned sg,\n"
            f"        unsigned cs, unsigned l16, unsigned o1, unsigned o2, float (&a)[{nt}]) {{\n    asm volatile(\n"
            + "".join(f'        "{l}\\n"\n' for l in lines)
            + "        : " + ", ".join(f'[a{c}]"=&v"(a[{c}])' for c in range(nt))
            + '\n        : [pl]"s"((unsigned) (uintptr_t) p), [ph]"s"((unsigned) ((uintptr_t) p >> 32)), [y]"s"(y), [n]"s"(n), [sg]"s"(sg), [cs]"s"(cs),\n'
            + '          [l16]"v"(l16), [o1]"v"(o1), [o2]"v"(o2)\n        : ' + ", ".join(clob) + ");\n}\n")


HEAD = '''// Generated by gen_mv_kq.py: change that file, not this one. gfx906, wave64.
// G9_MV_KQ (default 1): dense v4 Q4_K / Q5_K matvecs, 1 to 4 columns a launch, the same bits as k_mv_q8 (mv.hip).
#include "mv_kq.h"
#include "device.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdlib>

namespace g9 {
struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36 && Q8_BYTES == 36 && QK8 == 32);

// n superblocks, sg apart, of one 64-row group: p the first one, y its activations, cs bytes between two columns
template <bool Q5, int NT> __device__ void kq_wave(const uint8_t * p, const block_q8_1 * y, unsigned n, unsigned sg, unsigned cs, unsigned l16,
        unsigned o1, unsigned o2, float (&a)[NT]);

'''

TAIL = '''
template <bool Q5, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(4))) k_mv_kq(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y,
        int64_t ystride, float * __restrict__ out, int64_t ostride, int N, int nq, int nr, size_t rg_bytes, int64_t pstride, int S, int SG) {
    extern __shared__ float red[];
    constexpr unsigned SB = Q5 ? 11264 : 9216, GP = NT <= 2 ? 4 : 2;
    const unsigned lane = threadIdx.x % 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), first = blockIdx.y * S + wave, n = nq + (first < nr);   // superblocks of this wave
    float a[NT];
    if (n > 0) {
        // where lane l finds the activation words whose sum it makes: column, pair in the table, block of the pair, word
        const unsigned u = lane / 8 < NT * GP ? lane / 8 : 0, k = lane % 4;
        const unsigned cs = (unsigned) ystride * 36, o2 = u % NT * cs + (2 * (u / NT) + lane / 4 % 2) * 36;
        kq_wave<Q5, NT>(Wm + (size_t) blockIdx.x * rg_bytes + (size_t) first * SB, y + (int64_t) first * 8, n, SG, cs,
                        lane * 16, o2 + 4 * k, o2, a);
    } else
#pragma unroll
        for (int t = 0; t < NT; ++t) a[t] = 0.0f;
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = a[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
        for (int w = 0; w < S; ++w)   // k_mv_q8's order: wave 0 first
#pragma unroll
            for (int t = 0; t < NT; ++t) s[t] += red[(t * S + w) * 64 + lane];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s[t];
    }
}

template <bool Q5, int NT>
static void launch(const V4Layout & L, const uint8_t * W, const void * y, int64_t ys, float * out, int64_t os, int S, int ks, int64_t ps, hipStream_t s) {
    k_mv_kq<Q5, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(W, (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full / (S * ks), (int) L.nsb_full % (S * ks), L.rg_bytes, ps, S, S * ks);
}

bool mv_kq(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, int S, int ks, int64_t ps, hipStream_t s) {
    static const bool on = !getenv("G9_MV_KQ") || atoi(getenv("G9_MV_KQ")) != 0;
    static const int nc = getenv("G9_MV_KQ_NC") ? std::min(4, std::max(1, atoi(getenv("G9_MV_KQ_NC")))) : 4;   // columns a launch
    const V4Layout & L = W.L;
    if (!on || (L.type != GGML_TYPE_Q4_K && L.type != GGML_TYPE_Q5_K) || L.row || L.r11 || L.rem || L.n_mat != 1 || nt < 1 || S < 1 || S > 8) return false;
    if (nt > 1 && (ys < 0 || (nc - 1) * ys * 36 > INT32_MAX)) return false;   // column offsets are 32 bits
    const uint8_t * p = W.mat(m);
    const bool q5 = L.type == GGML_TYPE_Q5_K;
    while (nt > 0) {
        const int c = std::min(nt, nc);
#define G9_KQ(NT) case NT: q5 ? launch<true, NT>(L, p, y, ys, out, os, S, ks, ps, s) : launch<false, NT>(L, p, y, ys, out, os, S, ks, ps, s); break
        switch (c) { G9_KQ(1); G9_KQ(2); G9_KQ(3); G9_KQ(4); }
#undef G9_KQ
        y = (const uint8_t *) y + c * ys * 36; out += c * os; nt -= c;
    }
    return true;
}

} // namespace g9
'''


def generate():
    return HEAD + "\n".join(emit(q, n) for q in (False, True) for n in (1, 2, 3, 4)) + TAIL


if __name__ == "__main__":
    Path(__file__).with_name("mv_kq.hip").write_text(generate(), newline="\n")

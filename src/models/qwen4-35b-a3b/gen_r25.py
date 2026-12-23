#!/usr/bin/env python3
"""Regenerate the gfx906 R11 readers. Run in the source tree, no HIP tools needed."""
from pathlib import Path

TARGET = Path("src/models/qwen4-35b-a3b/qwen4_r25.hip")


def vr(i, n=4):
    return f"v[{i}:{i+n-1}]"


def off(n):
    assert -4096 <= n <= 4095
    return f" offset:{n}" if n else ""


def inline(lines, inputs, nv, ns, outputs='[a]"=&v"(a)', vcc=False):
    """Clang owns every operand, including early-clobber outputs. Never name s32/s33."""
    clobber = ["memory", "scc"] + (["vcc"] if vcc else [])
    clobber += [f"s{i}" for i in range(36, ns)]
    clobber += [f"v{i}" for i in range(nv)]
    return ("    asm volatile(\n" + "".join(f'        "{line}\\n"\n' for line in lines)
            + f'        : {outputs}\n        : {inputs}\n        : '
            + ", ".join(f'"{c}"' for c in clobber) + ");")


def q8(count, step):
    """Shared rank. Two Q8_0 banks, scalar activations, four ordered FMAs per block."""
    assert count % 2 == 0
    o = ["v_lshlrev_b32_e32 v36, 4, %[lane]", "v_lshlrev_b32_e32 v37, 2, %[lane]",
         "v_add_u32_e32 v37, 4096, v37", "v_mov_b32_e32 %[a], 0",
         "s_mov_b32 s54, 0", "s_mov_b32 s56, 0"]

    def load(b):
        o.extend(["v_add_u32_e32 v38, s56, v36", "v_add_u32_e32 v39, s56, v37"])
        for j in range(4):
            o.append(f"global_load_dwordx4 {vr(b+4*j)}, v38, %[p]{off(1024*j)}")
        o.append(f"global_load_dword v{b+16}, v39, %[p]")

    load(0)
    o.append("1:")
    for b in (0, 17):
        o.extend(["s_add_u32 s55, s54, 64", "s_load_dwordx16 s[36:51], %[y], s54",
                  "s_load_dwordx2 s[52:53], %[y], s55", f"s_add_u32 s54, s54, {72*step}",
                  f"s_add_u32 s56, s56, {4352*step}"])
        if b:
            o.extend([f"s_cmp_lt_u32 s56, {count*step*4352}", "s_cbranch_scc0 2f"])
        load(17-b)
        if b:
            o.extend(["s_branch 3f", "2:", "s_waitcnt vmcnt(0)", "3:"])
        # Align in place, preserving the high fp16 scale in word 8.
        o.extend(["s_waitcnt vmcnt(9)", f"v_cvt_f32_f16_e32 v34, v{b}"])
        for j in range(8):
            if j in (3, 7):
                o.append(f"s_waitcnt vmcnt({8 if j == 3 else 7})")
            o.append(f"v_alignbyte_b32 v{b+j}, v{b+j+1}, v{b+j}, 2")
        o.append("s_waitcnt lgkmcnt(0)")
        for h in range(2):
            if h:
                o.extend([f"v_lshrrev_b32_e32 v34, 16, v{b+8}", "v_cvt_f32_f16_e32 v34, v34"])
            o.append(f"v_cvt_f32_f16_e32 v35, s{36+9*h}")
            x, y = b+9*h, 37+9*h
            for j in (0, 1):
                for i in range(0, 8, 2):
                    if h and i+j == 7:
                        o.append("s_waitcnt vmcnt(5)")
                    # B begins at word 9. Wait before the FIRST access to 12..15.
                    if h and i == 4 and j == 0:
                        o.append("s_waitcnt vmcnt(6)")
                    add = f"v{x+i}" if j else "0"
                    o.append(f"v_dot4_i32_i8 v{x+i}, v{x+i+j}, s{y+i+j}, {add}")
                if not j:
                    o.append("v_mul_f32_e32 v34, v34, v35")
            for i in range(0, 8, 2):
                o.append(f"v_cvt_f32_i32_e32 v{x+i}, v{x+i}")
            for i in range(0, 8, 2):
                o.append(f"v_fmac_f32_e32 %[a], v34, v{x+i}")
    o.extend([f"s_cmp_lt_u32 s56, {count*step*4352}", "s_cbranch_scc1 1b"])
    return inline(o, '[lane]"v"(lane), [p]"s"(p), [y]"s"(y)', 40, 57)


class Window:
    """Issue a quad as soon as its slot is free. Track outstanding GLOBALs in issue order."""
    def __init__(self, lines, order, slots):
        self.o, self.order = lines, list(order)
        self.free = list(slots)
        self.reg, self.pending = {}, []

    def issue(self):
        while self.order and (self.free or self.order[0] == 26):
            q = self.order.pop(0)
            assert q not in self.reg
            self.pending.append(q)
            if q == 26:  # single word 104 in its own 256-byte plane
                self.reg[q] = 39
                self.o += ["v_lshlrev_b32_e32 v37, 2, %[lane]", "v_add_u32_e32 v37, 26624, v37",
                           "global_load_dword v39, v37, %[p]"]
            else:
                r = self.reg[q] = self.free.pop(0)
                addr = 36
                if q >= 4:
                    self.o.append(f"v_add_u32_e32 v37, {4096*(q//4)}, v36")
                    addr = 37
                self.o.append(f"global_load_dwordx4 {vr(r)}, v{addr}, %[p]{off((q%4)*1024)}")

    def get(self, *words):
        qs = [w//4 for w in words]
        n = max((self.pending.index(q)+1 for q in qs if q in self.pending), default=0)
        if n:
            del self.pending[:n]
            self.o.append(f"s_waitcnt vmcnt({len(self.pending)})")
        return [f"v{self.reg[q]+w%4}" for q, w in zip(qs, words)]

    def release(self, q):
        assert q not in self.pending
        r = self.reg.pop(q)
        if q != 26:
            self.free.append(r)


def q6():
    # LDS within one wave: 32 x int4, 32 corrections, 32 duplicated ds words.
    # A half starts at 16*lane + 4*(lane/2) + 4. Both GLOBALs precede all weights.
    o = ["v_lshlrev_b32_e32 v36, 4, %[lane]", "v_lshrrev_b32_e32 v33, 1, %[lane]",
         "v_lshl_add_u32 v34, v33, 2, v36", "v_mul_lo_u32 v33, v33, 36",
         "v_cmp_gt_u32_e32 vcc, 32, %[lane]", "s_and_saveexec_b64 s[40:41], vcc",
         "global_load_dwordx4 v[20:23], v34, %[y] offset:4", "global_load_dword v25, v33, %[y]",
         "s_or_b64 exec, exec, s[40:41]"]
    # q13 = d0|d1 and the first three codes of block 1. q25 also contains code 100.
    win = Window(o, [0, 12, *range(1, 12), 13, 25, 26, *range(14, 25)], range(0, 20, 4))
    win.issue()
    o += ["s_mov_b32 s38, 0x0c0c0c0c", "s_mov_b32 s39, 0x30303030",
          "s_mov_b32 s42, 0xe0e0e0e0", "v_mov_b32_e32 v35, 0",
          "v_add_u32_e32 v32, %[lds], v36", "v_lshl_add_u32 v33, %[lane], 2, %[lds]",
          "v_cmp_gt_u32_e32 vcc, 32, %[lane]", "s_and_saveexec_b64 s[40:41], vcc",
          f"s_waitcnt vmcnt({len(win.pending)})",
          "v_dot4_i32_i8 v24, s42, v20, 0", "ds_write_b64 v32, v[20:21]",
          "v_dot4_i32_i8 v24, s42, v21, v24", "ds_write_b64 v32, v[22:23] offset:8",
          "v_dot4_i32_i8 v24, s42, v22, v24", "v_dot4_i32_i8 v24, s42, v23, v24",
          "ds_write2_b32 v33, v24, v25 offset0:128 offset1:160",
          "s_or_b64 exec, exec, s[40:41]", "s_waitcnt lgkmcnt(0)"]

    def read(i):
        b = 20 + 6*(i%2)
        o.extend([f"ds_read_b128 {vr(b)}, %[lds]{off(16*i)}",
                  f"ds_read2_b32 {vr(b+4,2)}, %[lds] offset0:{128+i} offset1:{160+i}"])

    read(0)
    read(1)
    for i in range(32):
        h, j = divmod(i, 16)
        b = 20 + 6*(i%2)
        w = 53*h + j*3
        x, y, z = win.get(w, w+1, w+2)
        dot = f"v{b+4}"
        o += [f"v_lshrrev_b32_e32 v32, 6, {x}", f"v_and_b32_e32 v33, 0x3f3f3f3f, {x}",
              "v_and_b32_e32 v32, 0x03030303, v32", f"v_lshrrev_b32_e32 v34, 4, {y}",
              f"s_waitcnt lgkmcnt({2 if i < 31 else 0})",
              f"v_dot4_i32_i8 {dot}, v33, v{b}, {dot}", "v_and_or_b32 v32, v34, s38, v32",
              f"v_and_b32_e32 v33, 0x3f3f3f3f, {y}", f"v_lshrrev_b32_e32 v34, 2, {z}",
              f"v_dot4_i32_i8 {dot}, v33, v{b+1}, {dot}", "v_and_or_b32 v32, v34, s39, v32",
              f"v_and_b32_e32 v33, 0x3f3f3f3f, {z}", f"v_dot4_i32_i8 {dot}, v33, v{b+2}, {dot}"]
        sc, = win.get(53*h + 48 + j//4)
        o.append(f"v_bfe_i32 v34, {sc}, {8*(j%4)}, 8" if j%4 != 3 else f"v_ashrrev_i32_e32 v34, 24, {sc}")
        o.append(f"v_dot4_i32_i8 {dot}, v32, v{b+3}, {dot}")
        if i == 15:
            d, = win.get(52)
            o.append(f"v_mov_b32_e32 v38, {d}")
        # Free only fully consumed quad slots. The last quad spans codes AND scales.
        for q in range(w//4, (w+2)//4+1):
            if q*4+3 <= w+2 and q != 25:
                win.release(q)
        if i == 15:
            win.release(12)
        win.issue()
        o += [f"v_mul_lo_u32 {dot}, {dot}, v34", f"v_cvt_f32_i32_e32 {dot}, {dot}",
              f"v_fma_mix_f32 v35, v{b+5}, {dot}, v35 op_sel_hi:[1,0,0]"]
        if i+2 < 32:
            read(i+2)
        if i == 15:
            o += ["v_fma_mix_f32 %[a], v35, v38, 0 op_sel_hi:[0,1,0]", "v_mov_b32_e32 v35, 0"]
    o.append("v_fma_mix_f32 %[a], v35, v38, %[a] op_sel:[0,1,0] op_sel_hi:[0,1,0]")
    assert not win.pending and not win.order and set(win.reg) == {25, 26}
    return inline(o, '[lane]"v"(lane), [lds]"v"(lds), [p]"s"(p), [y]"s"(y)', 40, 43, vcc=True)


HEADER = '''// Generated by gen_r25.py. gfx906, wave64, R11 packed experts only.
#include "r19.h"
#include <hip/hip_fp16.h>
#include <cmath>

namespace g9 {
struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36 && Q8_BYTES == 36 && QK8 == 32);

// On gfx906 the low 32 bits of an LDS pointer are its byte offset.
// Each wave owns all 192 words until it publishes its partial sum.
static __device__ __forceinline__ float r25_q6(const uint8_t * p, const block_q8_1 * y,
        unsigned lane, unsigned lds) {
    float a;
@Q6@
    return a;
}
'''

DOWN = '''
static __device__ __forceinline__ float r25_shared_down(const uint8_t * p, const block_q8_1 * y, unsigned lane) {
    float a;
@Q8@
    return a;
}

__global__ void __launch_bounds__(576) __attribute__((amdgpu_num_vgpr(48)))
k_q4_r25_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg,
        const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd, size_t srg_bytes,
        const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    __shared__ __align__(16) float slab[9][192];
    const unsigned t = blockIdx.x, r = blockIdx.y, lane = threadIdx.x % 64;
    const unsigned k = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    float a;
    if (k < 8) {
        const unsigned z = 8*t + k;
        const int e = __builtin_amdgcn_readfirstlane(ids[z]);
        const uint8_t * p = Wd + (size_t)e * mat_bytes + r * rg_bytes;
        a = r25_q6(p, hq + z*16, lane, (unsigned)(uintptr_t)slab[k]);
    } else {
        a = r25_shared_down(Sd + r * srg_bytes, shq + t*16, lane);
    }
    slab[k][lane] = a;
    __syncthreads();
    if (!k) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(wts[8*t+j], slab[j][lane], s);
        out[t*2048 + r*64 + lane] = fmaf(slab[8][lane], sg[t], s);
    }
}

void q4_r25_down(int nt, const DevMat & Wd, const DevMat & Sd, const int * ids, const float * wts,
        const float * sg, const block_q8_1 * hq, const block_q8_1 * shq, float * out, hipStream_t st) {
    k_q4_r25_down<<<dim3(nt, 32), 576, 0, st>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq,
                                                Sd.mat(0), Sd.L.rg_bytes, shq, out);
}
'''


def generate():
    src = HEADER.replace("@Q6@", q6()) + DOWN.replace("@Q8@", q8(8, 1))
    return src + '\n} // namespace g9\n'


if __name__ == "__main__":
    TARGET.write_text(generate())

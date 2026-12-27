# mmq_pf_asm.py: the k loop of k_mmq_pf (Q8_0 v4 prompt GEMM, gfx906) as one hand-scheduled inline asm block.
# Run: python3 mmq_pf_asm.py > mmq_pf_asm.inc (G: LDS issue spacing in VALU instructions, default 2).
#
# Same tiles (128 rows x 64 tokens a block, 128-k steps, 2 blocks a CU), same LDS layout, same thread layout (rows rg + 16 i,
# tokens tg + 16 j) and the same arithmetic per output: each 32-k block's dot is one exact int32 sum s0 (8 v_dot4_i32_i8;
# int32 addition is exact, so the grouping inside a block cannot change s0), then v_cvt_f32_i32, v_mul_f32 sa * d,
# v_fmac_f32 into the accumulator, blocks in k order. So every output is bit-identical to k_mmq_pf.
#
# What changes is the schedule:
#  - an output's 8 dot4 run as two halves (w0 for all 4 tokens, then w1), so a row's w0 half is free (the next row's w0 can
#    load) while its w1 half runs; the next block's x loads right after their last use in row 7;
#  - LDS reads are queued and issued one every G VALU instructions instead of in bursts (in-order issue: a wave blocked on a
#    full LDS queue stops issuing VALU too); waits are exact lgkmcnt values computed here, at most 15 outstanding;
#  - the next step's global loads are buffer loads with SGPR resources and SGPR k offsets (no per-step address VALU), issued
#    right after the step's first LDS reads; the realign (8 v_alignbyte + 2 cvt) runs before the first barrier;
#  - the LDS write addresses are kept in registers (k_mmq_pf recomputed them each step for register room).
#
# Fixed registers: acc v96..127 (acc[i][j] = v96 + 4i + j), x v56..87 (x[j][h] = v56 + 8j + 4h ..), w0 v88..91,
# w1 v92..95, d v52..55, sa A v48:49 B v50:51, s v44..47, t v43, bs + 1024 v42, prefetch: w v15..31, x v32..39, xd v40,
# scale 0 v41. The compiler keeps v0..v14 for tid and the 13 address inputs.
import os
import sys
from collections import deque

G = int(os.environ.get("G", "2"))
CAP = 15
out = []
pend = []          # outstanding LGKM ops in issue order (tags); LDS completes in order
q = deque()        # queued LDS / VMEM / SALU work: (fn, args, tags)
vcnt = [0]


def emit(s):
    out.append(s)


def R(a, b=None):
    return "v%d" % a if b is None else "v[%d:%d]" % (a, b)


def wait_idx(idx):
    emit("s_waitcnt lgkmcnt(%d)" % (len(pend) - idx - 1))
    del pend[:idx + 1]


def load(tag, ins):
    if len(pend) >= CAP:
        wait_idx(len(pend) - CAP)
    emit(ins)
    pend.append(tag)


def defer(fn, *a, tags=()):
    q.append((fn, a, set(tags)))


def issue_one():
    fn, a, _ = q.popleft()
    fn(*a)


def flush(tags=None):
    if tags is None:
        while q:
            issue_one()
        return
    last = max((k for k, it in enumerate(q) if it[2] & set(tags)), default=-1)
    for _ in range(last + 1):
        issue_one()


def wait(tags):
    flush(tags)
    idx = max((k for k, t in enumerate(pend) if t in tags), default=-1)
    if idx >= 0:
        wait_idx(idx)


def valu(s):
    emit(s)
    vcnt[0] += 1
    if q and vcnt[0] >= G:
        vcnt[0] = 0
        issue_one()


# ---- LDS reads of the compute (k_mmq_pf's tiles: lw[128][9] int4, lx[64][9] int4, lws[4][128], lxd[4][64] floats) ----
def ld_xj(b, h, j):
    load("x%d" % h, "ds_read_b128 %s, %%[bx] offset:%d" % (R(56 + 8 * j + 4 * h, 59 + 8 * j + 4 * h), 2304 * j + (2 * b + h) * 16))


def ld_w(b, i, h):
    r = 88 + 4 * h
    load("w%d" % h, "ds_read_b128 %s, %%[bw] offset:%d" % (R(r, r + 3), 2304 * i + (2 * b + h) * 16))


def ld_d(b):
    for p in range(2):
        load("d", "ds_read2_b32 %s, %%[bd] offset0:%d offset1:%d" % (R(52 + 2 * p, 53 + 2 * p), b * 64 + 32 * p, b * 64 + 32 * p + 16))


def ld_sa(b, i):   # rows i, i + 1 (i even): pair A (i % 4 == 0) or B
    r = 48 if i % 4 == 0 else 50
    base, o = ("%[bs]", b * 128 + i * 16) if b < 2 else ("v42", (b - 2) * 128 + i * 16)
    load("sa%d" % (i // 2 % 2), "ds_read2_b32 %s, %s offset0:%d offset1:%d" % (R(r, r + 1), base, o, o + 16))


def compute():
    # the step's 4 blocks; on entry x0(0) and w0(0, 0) are issued, the rest of block 0's first reads queued
    for b in range(4):
        for i in range(8):
            last = b == 3 and i == 7
            nb, ni = (b, i + 1) if i < 7 else (b + 1, 0)
            wait(["w0", "x0"])
            for j in range(4):
                for c in range(4):
                    valu("v_dot4_i32_i8 %s, %s, %s, %s" % (R(44 + j), R(88 + c), R(56 + 8 * j + c), "0" if c == 0 else R(44 + j)))
                if i == 7 and not last:
                    defer(ld_xj, nb, 0, j, tags=["x0"])
            if not last:
                defer(ld_w, nb, ni, 0, tags=["w0"])
            wait(["w1", "x1"])
            for j in range(4):
                for c in range(4):
                    valu("v_dot4_i32_i8 %s, %s, %s, %s" % (R(44 + j), R(92 + c), R(60 + 8 * j + c), R(44 + j)))
                if i == 7 and not last:
                    defer(ld_xj, nb, 1, j, tags=["x1"])
            if not last:
                defer(ld_w, nb, ni, 1, tags=["w1"])
            wait(["sa%d" % (i // 2 % 2), "d"])
            sar = (48 if i % 4 < 2 else 50) + i % 2
            for j in range(4):
                valu("v_cvt_f32_i32 %s, %s" % (R(44 + j), R(44 + j)))
                valu("v_mul_f32 v43, %s, %s" % (R(sar), R(52 + j)))
                valu("v_fmac_f32 %s, v43, %s" % (R(96 + 4 * i + j), R(44 + j)))
            if i % 2 == 1:   # the pair of rows i - 1, i is free: load the pair 2 rows ahead
                ni2, nb2 = i + 3, b
                if ni2 >= 8:
                    ni2, nb2 = ni2 - 8, b + 1
                if nb2 <= 3:
                    defer(ld_sa, nb2, ni2, tags=["sa%d" % (ni2 // 2 % 2)])
            if i == 7 and b < 3:
                defer(ld_d, b + 1, tags=["d"])
    flush()
    assert not pend, pend


# ---- the prefetch set: k_mmq_pf's loading (thread = row tid % 128 of superblock tid / 128: 17 words; x: two int4; xd: one
# float), as buffer loads; realigned in place as pf_q8_store; 8 LDS writes ----
PW, PX, PD, PS = 15, 32, 40, 41


def vload():
    emit("buffer_load_dwordx4 %s, %%[wo], %%[rw], %%[sw] offen" % R(PW, PW + 3))
    emit("buffer_load_dwordx4 %s, %%[wo], %%[rw], %%[sw] offen offset:1024" % R(PW + 4, PW + 7))
    emit("buffer_load_dwordx4 %s, %%[wo], %%[rw], %%[sw] offen offset:2048" % R(PW + 8, PW + 11))
    emit("buffer_load_dwordx4 %s, %%[wo], %%[rw], %%[sw] offen offset:3072" % R(PW + 12, PW + 15))
    emit("buffer_load_dword %s, %%[wot], %%[rw], %%[sw] offen" % R(PW + 16))
    emit("buffer_load_dwordx4 %s, %%[ox0], %%[rx], %%[sx] offen" % R(PX, PX + 3))
    emit("buffer_load_dwordx4 %s, %%[ox1], %%[rx], %%[sx] offen" % R(PX + 4, PX + 7))
    emit("buffer_load_dword %s, %%[od], %%[rd], %%[sd] offen" % R(PD))


def realign():
    emit("v_cvt_f32_f16 %s, %s" % (R(PS), R(PW)))   # scale of block 0: low half of word 0
    for d in range(8):                               # block 0's quants: bytes 2..33 of the row
        emit("v_alignbyte_b32 %s, %s, %s, 2" % (R(PW + d), R(PW + d + 1), R(PW + d)))
    emit("v_cvt_f32_f16_sdwa %s, %s dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1" % (R(PW + 8), R(PW + 8)))   # block 1's


def lwrite():
    for ins in ("ds_write_b128 %%[aw], %s" % R(PW, PW + 3),
                "ds_write_b128 %%[aw], %s offset:16" % R(PW + 4, PW + 7),
                "ds_write_b128 %%[aw], %s offset:32" % R(PW + 9, PW + 12),
                "ds_write_b128 %%[aw], %s offset:48" % R(PW + 13, PW + 16),
                "ds_write2_b32 %%[as], %s, %s offset1:128" % (R(PS), R(PW + 8)),
                "ds_write_b128 %%[ax], %s" % R(PX, PX + 3),
                "ds_write_b128 %%[ax], %s offset:4608" % R(PX + 4, PX + 7),
                "ds_write_b32 %%[ad], %s" % R(PD)):
        load("st", ins)


def advance():   # the next step's k offsets; past the last step the last step again (loaded, never used)
    emit("s_add_u32 %[sw], %[sw], 0x2200")
    emit("s_min_u32 %[sw], %[sw], %[swl]")
    emit("s_add_u32 %[sx], %[sx], 0x80")
    emit("s_min_u32 %[sx], %[sx], %[sxl]")
    emit("s_add_u32 %[sd], %[sd], 16")
    emit("s_min_u32 %[sd], %[sd], %[sdl]")


def barrier():
    wait(["st"])
    emit("s_barrier")


def step_phase():
    # the step's loads landed: realign, barrier (every wave done with the tiles), write, barrier (tiles complete), then
    # block 0's first reads now and the rest queued behind them, with the next step's loads
    emit("s_waitcnt vmcnt(0)")
    realign()
    barrier()
    lwrite()
    barrier()
    ld_xj(0, 0, 0); ld_xj(0, 0, 1); ld_xj(0, 0, 2); ld_xj(0, 0, 3); ld_w(0, 0, 0)
    for j in range(4):
        defer(ld_xj, 0, 1, j, tags=["x1"])
    defer(ld_w, 0, 0, 1, tags=["w1"])
    defer(ld_d, 0, tags=["d"])
    defer(ld_sa, 0, 0, tags=["sa0"])
    defer(ld_sa, 0, 2, tags=["sa1"])
    defer(vload)
    defer(advance)


emit("s_waitcnt vmcnt(0) lgkmcnt(0)")   # nothing of the compiler's in flight into the registers below
emit("v_add_u32 v42, 0x400, %[bs]")
vload()
advance()
step_phase()
state = (list(pend), [(f.__name__, a) for f, a, _ in q])
emit("1:")
compute()
step_phase()
assert (list(pend), [(f.__name__, a) for f, a, _ in q]) == state
emit("s_sub_u32 %[cnt], %[cnt], 1")
emit("s_cmp_lg_u32 %[cnt], 0")
emit("s_cbranch_scc1 1b")
flush()
emit("s_waitcnt vmcnt(0) lgkmcnt(0)")

clob = ", ".join('"v%d"' % r for r in range(15, 96))
accs = ", ".join('"+{v%d}"(acc[%d][%d])' % (96 + 4 * i + j, i, j) for i in range(8) for j in range(4))
w = sys.stdout.write
w("// generated by mmq_pf_asm.py (G=%d): %d instructions\n" % (G, len(out)))
w("#define G9_MMQ_PF_ASM(acc) \\\n  asm volatile( \\\n")
for l in out:
    w('    "%s\\n" \\\n' % l)
w('    : %s, [sw] "+s"(sw), [sx] "+s"(sx), [sd] "+s"(sd), [cnt] "+s"(cnt) \\\n' % accs)
w('    : [bw] "v"(bw), [bx] "v"(bx), [bs] "v"(bs), [bd] "v"(bd), [wo] "v"(wo), [wot] "v"(wot), [ox0] "v"(ox0), [ox1] "v"(ox1), \\\n'
  '      [od] "v"(od), [aw] "v"(aw), [as] "v"(as_), [ax] "v"(ax), [ad] "v"(ad), [rw] "s"(rw), [rx] "s"(rx), [rd] "s"(rd), \\\n'
  '      [swl] "s"(swl), [sxl] "s"(sxl), [sdl] "s"(sdl) \\\n')
w('    : %s, "scc", "memory")\n' % clob)

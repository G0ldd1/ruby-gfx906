#!/usr/bin/env python3
# Generates qsv_asm.inc: the chunk loop of k_qs_v6 (qwen4_qsread.inc) as one inline-asm block for gfx906.
# What k_qs_v2 does for a (kv head, query, 128 dims) wave, with every load issued well ahead of its use:
#  - V a chunk ahead in a ring: once entry b (4 keys, 4 VGPRs) of chunk c is summed, its VGPRs take entry b of the next
#    chunk. Vector loads complete in order, so entry b's 4 loads are in when at most 28 newer ones are outstanding.
#  - the softmax values (SGPR operands) a half entry ahead: 4 heads x 4 keys, double-buffered. Scalar loads complete
#    out of order, so each step waits for all of them (lgkmcnt(0)) and then asks for the next step's.
#  - the next-next chunk's 8 list ids at step 0 (waited at step 1), the chunk weights at step 8 (waited at step 9).
# The sums are k_qs_v2's, in its order: a[h][i] over entries b then keys k (v_fma_mix_f32, as the compiler emits for
# k_qs_v2), num[h][i] += w[h] * a[h][i] a chunk (v_fmac_f32), n += num after the last chunk of each g (v_add_f32).
import sys
RS = 1024            # bytes between the 4 rows of an entry: nkv * 512 (nkv == 2)
EK = 2112 * 4        # bytes between two heads' softmax rows (QS_KEYS floats)
WL = 66 * 4          # bytes between two heads' weight rows (QS_LDW floats)
# operands
N = ["%%%d" % i for i in range(16)]   # n[h][i] = N[2h + i] ("+v")
EP_LO, EP_HI, WP_LO, WP_HI, LS_LO, LS_HI, S_LO, S_HI, NF, NFX, IDT, NCH, NG, KB8, RS4, VOFF = ["%%%d" % i for i in range(16, 32)]
# fixed registers (clobbered)
Y = [36, 52]                 # Y[p]: s[Y[p] + 4 j + k] = value of head (4 hh + j), key k of the step
IDA, IDB, WC = 68, 76, 84    # ids of the next chunk (ready), of the one after (in flight), chunk weights
C, CN, CNN, EN0, T0, T1 = 20, 21, 22, 23, 24, 25   # (s32-s34: stack / frame registers, left alone)
BASE, EC, ENX, LSB = 26, 28, 30, 92
RING, A, NUM = 40, 72, 88    # v[RING + 4 b + r], v[A + 2 h + i], v[NUM + 2 h + i]
out = []
def e(s): out.append(s)
def s(i): return "s%d" % i
def sp(i): return "s[%d:%d]" % (i, i + 1)
def after(x, dst):   # dst = x + 16 < nch ? x + 16 : (x & 15) + 1 < ng ? (x & 15) + 1 : -1   (x >= 0)
    e("s_and_b32 %s, %s, 15" % (s(T0), s(x)))
    e("s_add_u32 %s, %s, 1" % (s(T0), s(T0)))
    e("s_cmp_lt_i32 %s, %s" % (s(T0), NG))
    e("s_cselect_b32 %s, %s, -1" % (s(T0), s(T0)))
    e("s_add_u32 %s, %s, 16" % (s(T1), s(x)))
    e("s_cmp_lt_i32 %s, %s" % (s(T1), NCH))
    e("s_cselect_b32 %s, %s, %s" % (s(dst), s(T1), s(T0)))
def load_ids(x, dst):   # raw list words of chunk max(x, 0): ls[min(8 x, KB - 8) ..] (past KB - 8 they are not used)
    e("s_max_i32 %s, %s, 0" % (s(T0), s(x)))
    e("s_lshl_b32 %s, %s, 3" % (s(T0), s(T0)))
    e("s_min_i32 %s, %s, %s" % (s(T0), s(T0), KB8))
    e("s_lshl_b32 %s, %s, 2" % (s(T0), s(T0)))
    e("s_add_u32 %s, %s, %s" % (s(LSB), LS_LO, s(T0)))
    e("s_addc_u32 %s, %s, 0" % (s(LSB + 1), LS_HI))
    e("s_load_dwordx8 s[%d:%d], %s, 0x0" % (dst, dst + 7, sp(LSB)))
def load_v(b, ids):   # entry en0 + b of the chunk whose ids are in ids: its 4 rows into ring slot b
    e("s_add_u32 %s, %s, %d" % (s(T1), s(EN0), b))
    e("s_cmp_lt_i32 %s, %s" % (s(T1), NF))
    e("s_cselect_b32 %s, %s, %s" % (s(T0), s(ids + b), IDT))
    e("s_mul_i32 %s, %s, %s" % (s(T0), s(T0), RS4))
    e("s_cmp_lt_i32 %s, %s" % (s(T1), NFX))
    e("s_cselect_b32 %s, %s, 0" % (s(T0), s(T0)))
    e("s_add_u32 %s, %s, %s" % (s(BASE), S_LO, s(T0)))
    e("s_addc_u32 %s, %s, 0" % (s(BASE + 1), S_HI))
    for r in range(4):
        e("global_load_dword v%d, %s, %s offset:%d" % (RING + 4 * b + r, VOFF, sp(BASE), r * RS))
def load_y(p, base, b, hh):
    for j in range(4):
        e("s_load_dwordx4 s[%d:%d], %s, 0x%x" % (Y[p] + 4 * j, Y[p] + 4 * j + 3, sp(base), (4 * hh + j) * EK + b * 16))
def chunk_base(x, dst):   # dst = ep + max(x, 0) * 128
    e("s_max_i32 %s, %s, 0" % (s(T0), s(x)))
    e("s_lshl_b32 %s, %s, 7" % (s(T0), s(T0)))
    e("s_add_u32 %s, %s, %s" % (s(dst), EP_LO, s(T0)))
    e("s_addc_u32 %s, %s, 0" % (s(dst + 1), EP_HI))
def zero(base, cnt):
    for i in range(cnt): e("v_mov_b32 v%d, 0" % (base + i))
# ---- prologue: chunk 0's ids and V, the next chunk's ids, chunk 0's first values
e("s_mov_b32 %s, 0" % s(C))
after(C, CN)
e("s_mov_b32 %s, 0" % s(EN0))
load_ids(C, IDA)
load_ids(CN, IDB)
e("s_waitcnt lgkmcnt(0)")
for b in range(8): load_v(b, IDA)
for i in range(8): e("s_mov_b32 %s, %s" % (s(IDA + i), s(IDB + i)))
chunk_base(C, EC)
load_y(0, EC, 0, 0)
after(CN, CNN)
e("s_cmp_lt_i32 %s, 0" % s(CN))
e("s_cselect_b32 %s, -1, %s" % (s(CNN), s(CNN)))
zero(A, 16); zero(NUM, 16)
# ---- a chunk
e("L_chunk_%=:")
chunk_base(C, EC)
chunk_base(CN, ENX)
e("s_max_i32 %s, %s, 0" % (s(EN0), s(CN)))
e("s_lshl_b32 %s, %s, 3" % (s(EN0), s(EN0)))
for st in range(16):
    b, hh = st // 2, st % 2
    p = st & 1
    e("s_waitcnt lgkmcnt(0)")
    if st < 15: load_y(p ^ 1, EC, (st + 1) // 2, (st + 1) % 2)
    else: load_y(p ^ 1, ENX, 0, 0)
    if st == 0: load_ids(CNN, IDB)
    if st == 8:
        e("s_lshl_b32 %s, %s, 2" % (s(T0), s(C)))
        e("s_add_u32 %s, %s, %s" % (s(LSB), WP_LO, s(T0)))
        e("s_addc_u32 %s, %s, 0" % (s(LSB + 1), WP_HI))
        for h in range(8): e("s_load_dword %s, %s, 0x%x" % (s(WC + h), sp(LSB), h * WL))
    if hh == 0: e("s_waitcnt vmcnt(28)")
    for j in range(4):
        h = 4 * hh + j
        for k in range(4):
            v = RING + 4 * b + k
            e("v_fma_mix_f32 v%d, %s, v%d, v%d op_sel_hi:[0,1,0]" % (A + 2 * h, s(Y[p] + 4 * j + k), v, A + 2 * h))
            e("v_fma_mix_f32 v%d, %s, v%d, v%d op_sel:[0,1,0] op_sel_hi:[0,1,0]" % (A + 2 * h + 1, s(Y[p] + 4 * j + k), v, A + 2 * h + 1))
    if hh == 1: load_v(b, IDA)
# chunk end: num += w a; after the last chunk of a g, n += num
for h in range(8):
    for i in range(2): e("v_fmac_f32 v%d, %s, v%d" % (NUM + 2 * h + i, s(WC + h), A + 2 * h + i))
zero(A, 16)
e("s_add_u32 %s, %s, 16" % (s(T0), s(C)))
e("s_cmp_lt_i32 %s, %s" % (s(T0), NCH))
e("s_cbranch_scc1 L_keep_%=")
for h in range(8):
    for i in range(2): e("v_add_f32 %s, v%d, %s" % (N[2 * h + i], NUM + 2 * h + i, N[2 * h + i]))
zero(NUM, 16)
e("L_keep_%=:")
e("s_cmp_lt_i32 %s, 0" % s(CN))
e("s_cbranch_scc1 L_end_%=")
for i in range(8): e("s_mov_b32 %s, %s" % (s(IDA + i), s(IDB + i)))
e("s_mov_b32 %s, %s" % (s(C), s(CN)))
e("s_mov_b32 %s, %s" % (s(CN), s(CNN)))
e("s_cmp_lt_i32 %s, 0" % s(CN))
e("s_cbranch_scc1 L_last_%=")
after(CN, CNN)
e("s_branch L_chunk_%=")
e("L_last_%=:")
e("s_mov_b32 %s, -1" % s(CNN))
e("s_branch L_chunk_%=")
e("L_end_%=:")
e("s_waitcnt vmcnt(0) lgkmcnt(0)")
lines = []
for l in out:
    lines.append('"' + l + '\\n"')
clob = ", ".join('"s%d"' % i for i in list(range(20, 32)) + list(range(36, 94))) + ", " + ", ".join('"v%d"' % i for i in range(40, 104))
hdr = "// generated by qsv_asm.py: do not edit\n"
mac = hdr + "#define G9_QSV_CHUNKS(n, ep_lo, ep_hi, wp_lo, wp_hi, ls_lo, ls_hi, S_lo, S_hi, nf, nfx, idt, nch, ng, kb8, rs4, voff) asm volatile( \\\n"
mac += " \\\n".join(lines) + " \\\n"
mac += ': "+v"(n[0][0]), "+v"(n[0][1]), "+v"(n[1][0]), "+v"(n[1][1]), "+v"(n[2][0]), "+v"(n[2][1]), "+v"(n[3][0]), "+v"(n[3][1]), ' \
       '"+v"(n[4][0]), "+v"(n[4][1]), "+v"(n[5][0]), "+v"(n[5][1]), "+v"(n[6][0]), "+v"(n[6][1]), "+v"(n[7][0]), "+v"(n[7][1]) \\\n'
mac += ': "s"(ep_lo), "s"(ep_hi), "s"(wp_lo), "s"(wp_hi), "s"(ls_lo), "s"(ls_hi), "s"(S_lo), "s"(S_hi), "s"(nf), "s"(nfx), "s"(idt), "s"(nch), "s"(ng), "s"(kb8), "s"(rs4), "v"(voff) \\\n'
mac += ': ' + clob + ', "scc", "vcc", "memory")\n'
open(sys.argv[1] if len(sys.argv) > 1 else "qsv_asm.inc", "w").write(mac)

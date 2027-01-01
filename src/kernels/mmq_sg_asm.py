# mmq_sg_asm.py: the k loop of k_mmq_sg (Q8_0 v4 prompt GEMM, gfx906; lane = row, activations in SGPRs, no LDS) as one
# inline asm block. Run: python3 mmq_sg_asm.py > mmq_sg_asm.inc
#
# A wave: the 64 rows of one v4 row group (lane = row) x 32 tokens; it walks k in 64-k superblocks (2 Q8_0 blocks).
# Per output (row, token) the arithmetic is k_mmq_pf's: each 32-k block's dot is one exact int32 sum s of 8
# v_dot4_i32_i8 (int32 adds are exact, so the order inside a block cannot change s), then v_cvt_f32_i32 s,
# v_mul_f32 t = d * sa and v_fmac_f32 acc += t * s, blocks in k order. So every output is bit-identical to k_mmq_pf.
#
# Why: k_mmq_pf runs at the 190 W cap (~1400 MHz). Its dot4s read both operands from VGPRs, which come from LDS (8 rows
# x 4 tokens a thread: 384 LDS bytes per 256 dot4 per lane). Here the activation operand is an SGPR (one value for the
# wave) and there is no LDS at all; weights go straight from memory to VGPRs and each weight word serves 32 tokens.
# The same instructions per output cost less energy, so the card holds ~1580 MHz at the same 190 W.
#  - weights: per superblock 17 words a lane (4 x dwordx4 + the tail word, k_mmq_pf's loads), two register sets: the
#    next superblock's words load while this one computes; realigned in place (8 v_alignbyte + 2 v_cvt_f32_f16);
#  - activations: a token's 64 quant bytes of the superblock are one s_load_dwordx16, its 2 scales one s_load_dwordx2;
#    two buffers of 2 tokens: the next pair loads while this pair computes. Scalar loads return out of order, so every
#    wait is lgkmcnt(0), placed where only the next pair's loads are outstanding;
#  - token offsets run in SGPRs and are clamped to the tile's last token (a partial tile loads that token again; its
#    sums are not stored); past the last superblock nothing more is loaded (weights: the offset is clamped).
#
# Registers: weight sets A v12..v28 (+ block 0's scale v29), B v30..v46 (+ v47); words 0..7 = block 0's quants after the
# realign, 8 = block 1's scale (f32), 9..16 = block 1's quants. s0 v48, s1 v49, t v50, v51; acc v52..v83 (token t = v52 + t).
# y buffers: token u's quants (x16) at YQ[b][u], its scales (x2) at YD[b][u]: buffer 0 s36..s71, buffer 1 s0..s31 and
# s72..s75. s32-s34 are left alone (the ABI's stack, frame and base pointers, which the compiler reserves).
#
# Sub-scales (python3 mmq_sg_asm.py sub > mmq_sgs_asm.inc, for k_mmq_sg<true>): weights whose 32-k scales are a 256-k
# superblock's D times a small integer (Q4_K, Q5_K, ...). A 64-k step sums both blocks' dots times their integers as
# int32 and takes one cvt and one fmac with the activations' scale of the 64 k: 20 VALU instructions instead of 22, and
# the acc is in units of D, rescaled by D / D_next once in 256 k (the last time by D itself). Same registers. The tail
# word of a 64-k step holds the two integers (bytes 0, 1) and, in the third step of four, the ratio's low half; in the
# fourth the ratio's high half comes first and the integers are bytes 2, 3. The quants are aligned: no realign.
# Their activations lie in the order the kernel reads them (k_qx64): a tile's [k / 64][32 tokens][64 quants], the scales
# [k / 64][32 tokens], so the offsets only count up. With tokens K bytes apart, a tile's 32 lines of one k fell on 8 of the
# scalar cache's 64 sets (K 6656, 19968; one set with K 4096), and its scales took 32 more lines: the waves waited.
#
# Mins (python3 mmq_sg_asm.py mins > mmq_sgm_asm.inc, k_mmq_sg<true>'s second loop): acc[t] += sum_j wm[row][j] xm[t][j], fp16
# pairs in fp32 sums (v_dot2_f32_f16), 32 columns a step. The same scheme: a row's 16 words in VGPRs (two sets, v12..v27 and
# v30..v45), a token's 16 in SGPRs (two buffers of 2 tokens), the next ones loading, the next step's tokens fetched into L2.
import sys

MINS = len(sys.argv) > 1 and sys.argv[1] == "mins"
SUB = len(sys.argv) > 1 and sys.argv[1] == "sub"

TB, NP = 32, 16
SETS = ((12, 29), (30, 47))
T0, T1, T2, T3 = 48, 49, 50, 51
YQ = ((36, 52), (0, 16))
YD = ((68, 70), (72, 74))
ACC = 52
out = []


def e(s):
    out.append(s)


def V(r):
    return "v%d" % r


def S(r):
    return "s%d" % r


def wload(r):
    e("buffer_load_dwordx4 v[%d:%d], %%[wo], %%[rw], %%[sw] offen" % (r, r + 3))
    e("buffer_load_dwordx4 v[%d:%d], %%[wo], %%[rw], %%[sw] offen offset:1024" % (r + 4, r + 7))
    e("buffer_load_dwordx4 v[%d:%d], %%[wo], %%[rw], %%[sw] offen offset:2048" % (r + 8, r + 11))
    e("buffer_load_dwordx4 v[%d:%d], %%[wo], %%[rw], %%[sw] offen offset:3072" % (r + 12, r + 15))
    e("buffer_load_dword v%d, %%[wot], %%[rw], %%[sw] offen" % (r + 16))


def yload(b):   # the next pair: tokens at the running offsets oq / od, clamped to the tile's last token
    for u in range(2):
        e("s_load_dwordx16 s[%d:%d], %%[yq], %%[oq]" % (YQ[b][u], YQ[b][u] + 15))
        if SUB:
            e("s_load_dword s%d, %%[yd], %%[od]" % YD[b][u])
        else:
            e("s_load_dwordx2 s[%d:%d], %%[yd], %%[od]" % (YD[b][u], YD[b][u] + 1))
        if SUB:
            e("s_add_u32 %[oq], %[oq], 64")
            e("s_add_u32 %[od], %[od], 4")
            continue
        e("s_add_u32 %[oq], %[oq], %[kq]")
        e("s_min_u32 %[oq], %[oq], %[oqm]")
        e("s_add_u32 %[od], %[od], %[kd]")
        e("s_min_u32 %[od], %[od], %[odm]")


def next_sb():   # the next superblock's y: k offsets and clamps + 64 / + 8 bytes, back to token 0
    if SUB:   # the next superblock's follow this one's
        e("s_add_u32 %[koq], %[koq], 0x800")
        return
    e("s_add_u32 %[koq], %[koq], 64")
    e("s_add_u32 %[oqm], %[oqm], 64")
    e("s_add_u32 %[kod], %[kod], 8")
    e("s_add_u32 %[odm], %[odm], 8")
    e("s_mov_b32 %[oq], %[koq]")
    e("s_mov_b32 %[od], %[kod]")


def token(rx, sx, b, u, t):
    q, d = YQ[b][u], YD[b][u]
    for i in range(8):
        e("v_dot4_i32_i8 %s, %s, %s, %s" % (V(T0), V(rx + i), S(q + i), "0" if i == 0 else V(T0)))
    for i in range(8):
        e("v_dot4_i32_i8 %s, %s, %s, %s" % (V(T1), V(rx + 9 + i), S(q + 8 + i), "0" if i == 0 else V(T1)))
    e("v_cvt_f32_i32 %s, %s" % (V(T0), V(T0)))
    e("v_mul_f32 %s, %s, %s" % (V(T2), S(d), V(sx)))
    e("v_fmac_f32 %s, %s, %s" % (V(ACC + t), V(T2), V(T0)))
    e("v_cvt_f32_i32 %s, %s" % (V(T1), V(T1)))
    e("v_mul_f32 %s, %s, %s" % (V(T3), S(d + 1), V(rx + 8)))
    e("v_fmac_f32 %s, %s, %s" % (V(ACC + t), V(T3), V(T1)))


def token_sub(rx, sx, b, u, t, last):
    q, d = YQ[b][u], YD[b][u]
    for i in range(8):
        e("v_dot4_i32_i8 %s, %s, %s, %s" % (V(T0), V(rx + i), S(q + i), "0" if i == 0 else V(T0)))
    for i in range(8):
        e("v_dot4_i32_i8 %s, %s, %s, %s" % (V(T1), V(rx + 8 + i), S(q + 8 + i), "0" if i == 0 else V(T1)))
    e("v_mul_i32_i24 %s, %s, %s" % (V(T0), V(T0), V(rx + 16)))
    e("v_mad_i32_i24 %s, %s, %s, %s" % (V(T0), V(T1), V(sx), V(T0)))
    e("v_cvt_f32_i32 %s, %s" % (V(T0), V(T0)))
    e("v_fmac_f32 %s, %s, %s" % (V(ACC + t), S(d), V(T0)))
    if last:
        e("v_mul_f32 %s, %s, %s" % (V(ACC + t), V(ACC + t), V(T3)))


def tail_sub(rx, sx, step):   # the integers into rx + 16 (block 0) and sx (block 1); T3: D / D_next, from steps 2 and 3
    w = V(rx + 16)
    if step == 2:
        e("v_lshrrev_b32 %s, 16, %s" % (V(T3), w))
    if step == 3:
        e("v_lshl_or_b32 %s, %s, 16, %s" % (V(T3), w, V(T3)))
    at = 16 if step == 3 else 0
    e("v_bfe_i32 %s, %s, %d, 8" % (V(sx), w, at + 8))
    e("v_bfe_i32 %s, %s, %d, 8" % (w, w, at))


def superblock(x, last_half, step=0):
    rx, sx = SETS[x]
    e("s_waitcnt vmcnt(0)")   # this set's words (loaded during the previous superblock)
    if SUB:
        tail_sub(rx, sx, step)
    else:
        e("v_cvt_f32_f16 %s, %s" % (V(sx), V(rx)))
        for i in range(8):
            e("v_alignbyte_b32 %s, %s, %s, 2" % (V(rx + i), V(rx + i + 1), V(rx + i)))
        e("v_cvt_f32_f16_sdwa %s, %s dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1" % (V(rx + 8), V(rx + 8)))
    e("s_add_u32 %[sw], %[sw], 0x1100")
    e("s_min_u32 %[sw], %[sw], %[swl]")
    wload(SETS[1 - x][0])
    # L2 prefetch: one dword of each tile token's 64-byte activation line of the next superblock (clamped to the
    # token's k range), so its scalar loads find the line in L2, not in HBM. Waited with the weights; v9 is never read.
    if SUB:   # ptb: the line's offset in the next superblock
        e("v_add_u32 %s, %%[koq], %%[ptb]" % V(T2))
    else:
        e("v_add3_u32 %s, %%[ptb], %%[koq], 64" % V(T2))
    e("v_min_u32 %s, %s, %%[ptm]" % (V(T2), V(T2)))
    e("global_load_dword v9, %s, %%[yq]" % V(T2))
    for p in range(NP):
        b = p % 2
        e("s_waitcnt lgkmcnt(0)")
        if p < NP - 1:
            yload(1 - b)
        else:
            next_sb()
            if last_half:   # the tile's last superblock: no next pair
                e("s_cmp_eq_u32 %%[cnt], %d" % (4 if SUB else 2))
                e("s_cbranch_scc1 2f")
            yload(1 - b)
            if last_half:
                e("2:")
        for u in range(2):
            if SUB:
                token_sub(rx, sx, b, u, 2 * p + u, step == 3)
            else:
                token(rx, sx, b, u, 2 * p + u)


def mins():
    def load_w(r):
        for i in range(4):
            e("buffer_load_dwordx4 v[%d:%d], %%[wmo], %%[rw], %%[sw] offen offset:%d" % (r + 4 * i, r + 4 * i + 3, 1024 * i))

    def load_y(b):
        for u in range(2):
            e("s_load_dwordx16 s[%d:%d], %%[yq], %%[oq]" % (YQ[b][u], YQ[b][u] + 15))
            e("s_add_u32 %[oq], %[oq], 64")

    e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    load_w(SETS[0][0])
    load_y(0)
    e("1:")
    for x in range(2):
        r = SETS[x][0]
        e("s_waitcnt vmcnt(0)")
        e("s_add_u32 %[sw], %[sw], 0x1000")
        e("s_min_u32 %[sw], %[sw], %[swl]")
        load_w(SETS[1 - x][0])
        e("v_add_u32 %s, %%[oq], %%[ptb]" % V(T0))
        e("v_min_u32 %s, %s, %%[ptm]" % (V(T0), V(T0)))
        e("global_load_dword v9, %s, %%[yq]" % V(T0))
        for p in range(NP):
            b = p % 2
            e("s_waitcnt lgkmcnt(0)")
            if p == NP - 1:   # the last step: no next pair
                e("s_cmp_eq_u32 %[cnt], 1")
                e("s_cbranch_scc1 %df" % (3 + x))
            load_y(1 - b)
            if p == NP - 1:
                e("%d:" % (3 + x))
            for u in range(2):
                for i in range(16):
                    a = V(ACC + 2 * p + u)
                    e("v_dot2_f32_f16 %s, %s, %s, %s" % (a, V(r + i), S(YQ[b][u] + i), a))
        e("s_sub_u32 %[cnt], %[cnt], 1")
        e("s_cmp_eq_u32 %[cnt], 0")
        e("s_cbranch_scc1 2f" if x == 0 else "s_cbranch_scc0 1b")
    e("2:")
    e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    w = sys.stdout.write
    w("// generated by mmq_sg_asm.py mins: %d instructions\n#define G9_MMQ_SGM_ASM(acc) \\\n  asm volatile( \\\n" % len(out))
    for l in out:
        w('    "%s\\n" \\\n' % l)
    w('    : %s, \\\n      [sw] "+s"(sw), [cnt] "+s"(cnt), [oq] "+s"(oq) \\\n' % ", ".join('"+{v%d}"(acc[%d])' % (ACC + t, t) for t in range(TB)))
    w('    : [wmo] "v"(wmo), [rw] "s"(rw), [swl] "s"(swl), [yq] "s"(yq), [ptb] "v"(ptb), [ptm] "v"(ptm) \\\n')
    w('    : %s, \\\n      %s, "scc", "memory")\n' % (", ".join('"v%d"' % r for r in [9] + list(range(12, T0 + 1))),
                                                     ", ".join('"s%d"' % r for r in sorted(r + i for bq in YQ for r in bq for i in range(16)))))


if MINS:
    mins()
    sys.exit()
e("s_waitcnt vmcnt(0) lgkmcnt(0)")   # nothing of the compiler's in flight into the registers below
wload(SETS[0][0])
e("s_mov_b32 %[oq], %[koq]")
e("s_mov_b32 %[od], " + ("0" if SUB else "%[kod]"))
yload(0)
e("1:")
if SUB:
    for k in range(4):
        superblock(k % 2, k == 3, k)
else:
    superblock(0, False)
    superblock(1, True)
e("s_sub_u32 %%[cnt], %%[cnt], %d" % (4 if SUB else 2))
e("s_cmp_lg_u32 %[cnt], 0")
e("s_cbranch_scc1 1b")
e("s_waitcnt vmcnt(0) lgkmcnt(0)")

w = sys.stdout.write
w("// generated by mmq_sg_asm.py%s: %d instructions\n" % (" sub" if SUB else "", len(out)))
w("#define G9_MMQ_SG%s_ASM(acc) \\\n  asm volatile( \\\n" % ("S" if SUB else ""))
for l in out:
    w('    "%s\\n" \\\n' % l)
accs = ", ".join('"+{v%d}"(acc[%d])' % (ACC + t, t) for t in range(TB))
clamped = "" if SUB else '[kod] "+s"(kod), [oqm] "+s"(oqm), [odm] "+s"(odm), '
strides = "" if SUB else '[kq] "s"(kq), [kd] "s"(kd), '
w('    : %s, \\\n      [sw] "+s"(sw), [cnt] "+s"(cnt), [koq] "+s"(koq), ' % accs + clamped + '[oq] "=&s"(oq), [od] "=&s"(od) \\\n')
w('    : [wo] "v"(wo), [wot] "v"(wot), [rw] "s"(rw), [swl] "s"(swl), ' + strides + '[yq] "s"(yq), [yd] "s"(yd), [ptb] "v"(ptb), [ptm] "v"(ptm) \\\n')
w('    : %s, \\\n      %s, "scc", "memory")\n' % (", ".join('"v%d"' % r for r in [9] + list(range(12, ACC))), ", ".join('"s%d"' % r for r in sorted({r + i for bq in YQ for r in bq for i in range(16)} | {r + i for bd in YD for r in bd for i in range(2)}))))

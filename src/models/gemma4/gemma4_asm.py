# gemma4_asm.py: the inner loops of a prompt pass (gfx906), each as one inline asm block: k_g4_mmq's, the experts, one a weight type,
# and dot2, the two matmuls of a sliding layer's attention (gemma4_wide.hip).
# Run: python3 gemma4_asm.py > gemma4_asm.inc
#
# A wave is the 64 rows of one v4 row group (lane = row) against an item's 8 .. 32 activation rows. It walks k in steps of 64
# (two q8_1 blocks, 18 words a row). As in k_mmq_sg (src/kernels/mmq_sg_asm.py) the activations sit in SGPRs: two buffers of two rows,
# the next pair on its way while this one is summed. The weights of a step are loaded during the step before and decoded once.
# The float operations and their order are Mmqk<Q4_K>::dot's, so Q4_K has mv_mmq_items' bits. Q5_1, for which there was no such kernel, adds the scale's term, then the min's.
#
# v12-27 quants (block 0, block 1), v28-29 scales, v30-31 mins, v32-43 raw words (Q4_K: 8, then the superblock's header), v44-47
# temporaries, v48-79 sums. s0-31, s36-75: the two buffers. s32-34 stay the ABI's.
#
# dot2: fp16 pairs, sums in fp32 (v_dot2_f32_f16). A wave is 64 rows of A (a lane each, 16 words a step) against 32 rows of B in SGPRs.
import sys

NC = 32
Q, SC, MN, R, H, T, ACC = 12, 28, 30, 32, 40, 44, 48
YQ = ((36, 52), (0, 16))
YD = ((68, 70), (72, 74))


def gen(q51):
    out = []
    e = out.append

    def wload():   # the step at sw
        if q51:
            e("buffer_load_dwordx4 v[32:35], %[wo], %[rw], %[sw] offen")
            e("buffer_load_dword v36, %[wot], %[rw], %[sw] offen offset:1024")
            e("buffer_load_dword v37, %[wot], %[rw], %[sw] offen offset:1280")
            e("buffer_load_dwordx4 v[38:41], %[wo], %[rw], %[sw] offen offset:1536")
            e("buffer_load_dword v42, %[wot], %[rw], %[sw] offen offset:2560")
            e("buffer_load_dword v43, %[wot], %[rw], %[sw] offen offset:2816")
        else:
            e("buffer_load_dwordx4 v[32:35], %[wo], %[rw], %[sw] offen offset:1024")
            e("buffer_load_dwordx4 v[36:39], %[wo], %[rw], %[sw] offen offset:2048")

    def yload(b):
        for u in range(2):
            e("s_load_dwordx16 s[%d:%d], %%[yq], %%[oq]" % (YQ[b][u], YQ[b][u] + 15))
            e("s_add_u32 %[od], %[oq], 64")
            e("s_load_dwordx2 s[%d:%d], %%[yq], %%[od]" % (YD[b][u], YD[b][u] + 1))
            e("s_add_u32 %[oq], %[oq], %[ys]")

    def word(b, u, i):   # word i of row u's 18
        return "s%d" % (YQ[b][u] + i if i < 16 else YD[b][u] + i - 16)

    def row(b, u, t):
        a = ACC + t
        for ib in range(2):
            x, head = T + ib, word(b, u, 9 * ib)
            for i in range(8):
                e("v_dot4_i32_i8 v%d, v%d, %s, %s" % (x, Q + 8 * ib + i, word(b, u, 9 * ib + 1 + i), "v%d" % x if i else "0"))
        for ib in range(2):
            x, y, head = T + ib, T + 2, word(b, u, 9 * ib)
            e("v_cvt_f32_i32 v%d, v%d" % (x, x))
            if q51:
                e("v_fma_mix_f32 v%d, %s, v%d, 0 op_sel_hi:[1,0,0]" % (y, head, SC + ib))
                e("v_fmac_f32 v%d, v%d, v%d" % (a, y, x))
                e("v_fma_mix_f32 v%d, %s, v%d, v%d op_sel:[1,0,0] op_sel_hi:[1,0,0]" % (a, head, MN + ib, a))
            else:
                e("v_mul_f32 v%d, v%d, v%d" % (x, SC + ib, x))
                e("v_fma_mix_f32 v%d, %s, v%d, v%d op_sel_hi:[1,0,0]" % (a, head, x, a))
                e("v_fma_mix_f32 v%d, %s, -v%d, v%d op_sel:[1,0,0] op_sel_hi:[1,0,0]" % (a, head, MN + ib, a))

    def decode_q51():
        for ib in range(2):
            r = R + 6 * ib
            e("v_cvt_f32_f16 v%d, v%d" % (SC + ib, r))
            e("v_cvt_f32_f16_sdwa v%d, v%d dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1" % (MN + ib, r))
            for i in range(8):
                n, q = r + 2 + i % 4, Q + 8 * ib + i
                if i == 0:
                    e("v_lshlrev_b32 v44, 4, v%d" % (r + 1))
                elif i > 1:
                    e("v_lshrrev_b32 v44, %d, v%d" % (4 * i - 4, r + 1))
                e("v_and_b32 v44, 0xf0, v%d" % (r + 1 if i == 1 else 44))
                e("v_mul_u32_u24 v44, 0x204081, v44")
                e("v_and_b32 v44, 0x10101010, v44")
                if i > 3:
                    e("v_lshrrev_b32 v45, 4, v%d" % n)
                e("v_bfi_b32 v%d, %%[low], v%d, v44" % (q, 45 if i > 3 else n))

    def scales(c):   # steps c of a 256-weight block: its sub-blocks 2 c and 2 c + 1
        for ib in range(2):
            at = 8 * ((2 * c + ib) % 4)
            s, m = SC + ib, MN + ib
            if c < 2:
                e("v_bfe_u32 v%d, v%d, %d, 6" % (s, H + 1, at))
                e("v_bfe_u32 v%d, v%d, %d, 6" % (m, H + 2, at))
            else:
                e("v_bfe_u32 v%d, v%d, %d, 4" % (s, H + 3, at))
                e("v_bfe_u32 v44, v%d, %d, 2" % (H + 1, at + 6))
                e("v_lshl_or_b32 v%d, v44, 4, v%d" % (s, s))
                e("v_bfe_u32 v%d, v%d, %d, 4" % (m, H + 3, at + 4))
                e("v_bfe_u32 v44, v%d, %d, 2" % (H + 2, at + 6))
                e("v_lshl_or_b32 v%d, v44, 4, v%d" % (m, m))
            e("v_cvt_f32_u32 v%d, v%d" % (s, s))
            e("v_cvt_f32_u32 v%d, v%d" % (m, m))
            e("v_fma_mix_f32 v%d, v%d, v%d, 0 op_sel_hi:[1,0,0]" % (s, H, s))
            e("v_fma_mix_f32 v%d, v%d, v%d, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" % (m, H, m))

    e("s_waitcnt vmcnt(0) lgkmcnt(0)")   # nothing of the compiler's in flight into the registers below
    if not q51:
        e("buffer_load_dwordx4 v[40:43], %[wo], %[rw], %[sw] offen")
        e("s_mov_b32 %[c], 0")
    wload()
    e("s_mov_b32 %[ko], 0")
    e("s_mov_b32 %[oq], 0")
    yload(0)
    e("1:")
    e("s_waitcnt vmcnt(0)")
    if q51:
        decode_q51()
        e("s_add_u32 %[sw], %[sw], 0xc00")
        e("s_min_u32 %[sw], %[sw], %[swl]")
    else:
        for i in range(8):
            e("v_and_b32 v%d, %%[low], v%d" % (Q + i, R + i))
            e("v_lshrrev_b32 v%d, 4, v%d" % (Q + 8 + i, R + i))
            e("v_and_b32 v%d, %%[low], v%d" % (Q + 8 + i, Q + 8 + i))
        for c in range(3):
            e("s_cmp_eq_u32 %%[c], %d" % c)
            e("s_cbranch_scc1 1%df" % c)
        scales(3)   # the next step opens a superblock
        e("s_mov_b32 %[c], 0")
        e("s_add_u32 %[sw], %[sw], 0xc00")
        e("s_min_u32 %[sw], %[sw], %[swl]")
        e("buffer_load_dwordx4 v[40:43], %[wo], %[rw], %[sw] offen")
        e("s_branch 13f")
        for c in range(3):
            e("1%d:" % c)
            scales(c)
            if c < 2:
                e("s_branch 14f")
        e("14:")
        e("s_add_u32 %[c], %[c], 1")
        e("s_add_u32 %[sw], %[sw], 0x800")
        e("s_min_u32 %[sw], %[sw], %[swl]")
        e("13:")
    wload()
    # a word of each row's next 72 bytes (two lines), so that the scalar loads find them in L2. v9 is never read
    e("v_add_u32 v46, %[ko], %[ptb]")
    e("v_min_u32 v46, v46, %[ptm]")
    e("global_load_dword v9, v46, %[yq]")
    e("s_cmp_gt_u32 %[cnt], 1")   # the next step's rows; after the last step, this one's again
    e("s_cselect_b32 %[od], 72, 0")
    e("s_add_u32 %[ko], %[ko], %[od]")
    for p in range(NC // 2):
        b = p % 2
        e("s_waitcnt lgkmcnt(0)")
        if p % 4 == 3:
            e("s_cmp_eq_u32 %%[nr], %d" % (2 * p + 2))
            e("s_cselect_b32 %[oq], %[ko], %[oq]")
        yload(1 - b)
        for u in range(2):
            row(b, u, 2 * p + u)
        if p % 4 == 3 and p < NC // 2 - 1:
            e("s_cmp_eq_u32 %%[nr], %d" % (2 * p + 2))
            e("s_cbranch_scc1 2f")
    e("2:")
    e("s_sub_u32 %[cnt], %[cnt], 1")
    e("s_cmp_lg_u32 %[cnt], 0")
    e("s_cbranch_scc1 1b")
    e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    return out


def dot2():
    out = []
    e = out.append

    def aload(r):
        for i in range(4):
            e("buffer_load_dwordx4 v[%d:%d], %%[wo], %%[rw], %%[sw] offen%s" % (r + 4 * i, r + 4 * i + 3, " offset:%d" % (1024 * i) if i else ""))

    def bload(b):
        for u in range(2):
            e("s_load_dwordx16 s[%d:%d], %%[yq], %%[oq]" % (YQ[b][u], YQ[b][u] + 15))
            e("s_add_u32 %[oq], %[oq], %[ys]")

    e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    aload(12)
    e("s_mov_b32 %[ko], 0")
    e("s_mov_b32 %[oq], 0")
    bload(0)
    e("1:")
    for x in range(2):
        now, then = (12, 28) if x == 0 else (28, 12)
        e("s_waitcnt vmcnt(0)")
        e("s_add_u32 %[sw], %[sw], 0x1000")
        e("s_min_u32 %[sw], %[sw], %[swl]")
        aload(then)
        e("s_cmp_gt_u32 %[cnt], 1")
        e("s_cselect_b32 %[od], 64, 0")
        e("s_add_u32 %[ko], %[ko], %[od]")
        for p in range(NC // 2):
            b = p % 2
            e("s_waitcnt lgkmcnt(0)")
            if p == NC // 2 - 1:
                e("s_mov_b32 %[oq], %[ko]")
            bload(1 - b)
            for i in range(16):   # both rows side by side: a sum waits for the one before it
                for u in range(2):
                    a = ACC + 2 * p + u
                    e("v_dot2_f32_f16 v%d, v%d, s%d, v%d" % (a, now + i, YQ[b][u] + i, a))
        e("s_sub_u32 %[cnt], %[cnt], 1")
        e("s_cmp_lg_u32 %[cnt], 0")
        e("s_cbranch_scc%d %s" % ((0, "2f") if x == 0 else (1, "1b")))
    e("2:")
    e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    return out


w = sys.stdout.write
w("// generated by gemma4_asm.py\n")
for name, q51 in (("Q4K", False), ("Q51", True)):
    w("#define G4_MMQ_%s_ASM(acc) \\\n  asm volatile( \\\n" % name)
    for l in gen(q51):
        w('    "%s\\n" \\\n' % l)
    w("    : %s, \\\n" % ", ".join('"+{v%d}"(acc[%d])' % (ACC + t, t) for t in range(NC)))
    w('      [sw] "+s"(sw), [cnt] "+s"(cnt), [ko] "=&s"(ko), [oq] "=&s"(oq), [od] "=&s"(od), [c] "=&s"(step) \\\n')
    w('    : [wo] "v"(wo), [wot] "v"(wot), [rw] "s"(rw), [swl] "s"(swl), [ys] "s"(ys), [yq] "s"(yq), [nr] "s"(nr), [low] "s"(0x0F0F0F0F), [ptb] "v"(ptb), [ptm] "v"(ptm) \\\n')
    w('    : %s, \\\n      %s, "scc", "memory")\n' % (", ".join('"v%d"' % r for r in [9] + list(range(12, ACC))), ", ".join('"s%d"' % r for r in list(range(32)) + list(range(36, 76)))))
w("#define G4_DOT2_ASM(acc) \\\n  asm volatile( \\\n")
for l in dot2():
    w('    "%s\\n" \\\n' % l)
w("    : %s, \\\n" % ", ".join('"+{v%d}"(acc[%d])' % (ACC + t, t) for t in range(NC)))
w('      [sw] "+s"(sw), [cnt] "+s"(cnt), [ko] "=&s"(ko), [oq] "=&s"(oq), [od] "=&s"(od) \\\n')
w('    : [wo] "v"(wo), [rw] "s"(rw), [swl] "s"(swl), [ys] "s"(ys), [yq] "s"(yq) \\\n')
w('    : %s, \\\n      %s, "scc", "memory")\n' % (", ".join('"v%d"' % r for r in range(12, 44)), ", ".join('"s%d"' % r for r in list(range(32)) + list(range(36, 68)))))

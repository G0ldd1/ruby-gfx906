#!/usr/bin/env python3
# scan9_asm.py [P] > scan9_asm.inc: the whole chunk loop of k_gdn_pf_scan_c9 (every full chunk of TC = 8 tokens) as one
# inline-asm block: staging (global -> registers -> LDS, two LDS buffers, one barrier a chunk), the 8 steps, the
# deferred output stores. Per step the same instructions as k_gdn_pf_scan_c2's compiled step, so the same bits:
#   kv = fma(k0, m0, 0); kv = fmac(k_r, m_r) r = 1..7; 4 x v_add_f32_dpp row_ror 8, 4, 2, 1
#   d = fma(-eg, kv, v); d = be * d
#   m'_r = k_r * d; m'_r = fmac(eg, m_r)        (the new state lands in the k registers: the two sets swap roles a step)
#   at = fma(q0, m'0, 0); at = fmac(q_r, m'_r); 4 x v_add_f32_dpp; res = lane lc == tt ? at : res
#   per chunk: res = scale * res, stored by lanes lc < 8 (token c0 + lc)
# exp(g) when staged: the compiler's expf sequence for k_gdn_pf_scan_c2, instruction for instruction.
# Pinned VGPRs P .. P + 39, pinned SGPRs s64 .. s79 (bases, temps, loop counter, buffer toggle).
# exec: the masked stores and LDS writes set it, then put back the value saved in %[ex] at the start, so exec is not a
# clobber (the compiler reserves it).
import sys
P = int(sys.argv[1]) if len(sys.argv) > 1 else 24
TC, SV, CPP = 8, 128, 16
BUF = 2 * TC * SV * 4 + TC * CPP * 4 + TC * 2 * 4     # 8768: k, q, v, g of one chunk
QOFF, LVOFF, LGOFF = TC * SV * 4, 2 * TC * SV * 4, 2 * TC * SV * 4 + TC * CPP * 4
A, B, Q = P, P + 8, P + 16
G0, G1, VR, KV, AT, RES = P + 24, P + 25, P + 26, P + 27, P + 28, P + 29
RK, RQ, RV, RG = P + 30, P + 34, P + 38, P + 39
NV = 40
SK, SQ, SVV, SG, SSO, ST, SN, SD = 64, 66, 68, 70, 72, 74, 78, 79

out = []
def e(s): out.append(s)
pend = []
def issue(name, ins):
    e(ins); pend.append(name)
def wait(name):
    if name not in pend: return
    i = pend.index(name); n = len(pend) - i - 1
    e("s_waitcnt lgkmcnt(%d)" % n)
    del pend[:i + 1]
def add64(r, x):
    e("s_add_u32 s%d, s%d, %s" % (r, r, x)); e("s_addc_u32 s%d, s%d, 0" % (r + 1, r + 1))

def fetch():
    for base, dst in ((SK, RK), (SQ, RQ)):
        e("s_mov_b32 s%d, s%d" % (ST, base)); e("s_mov_b32 s%d, s%d" % (ST + 1, base + 1))
        for u in range(4):
            if u: add64(ST, "%[us]")
            e("global_load_dword v%d, %%[okq], s[%d:%d]" % (dst + u, ST, ST + 1))
    e("global_load_dword v%d, %%[ov], s[%d:%d]" % (RV, SVV, SVV + 1))
    e("global_load_dword v%d, %%[og], s[%d:%d]" % (RG, SG, SG + 1))
    add64(SK, "%[dk]"); add64(SQ, "%[dk]"); add64(SVV, "%[dv]"); add64(SG, "%[dg]")

def stage(lbl):   # staged registers -> the LDS buffer at wk / wvg (temps: B regs)
    for u in range(4):
        e("ds_write_b32 %%[wk], v%d offset:%d" % (RK + u, u * 1024))
        e("ds_write_b32 %%[wk], v%d offset:%d" % (RQ + u, QOFF + u * 1024))
    e("s_cmp_eq_u32 %[w01], 0"); e("s_cbranch_scc1 %df" % lbl)
    e("ds_write_b32 %%[wvg], v%d offset:%d" % (RV, LVOFF))
    e("s_cmp_eq_u32 %[w0], 0"); e("s_cbranch_scc1 %df" % lbl)
    x, t0, t1, t2 = RG, B, B + 1, B + 2
    e("v_mul_f32 v%d, 0x3fb8aa3b, v%d" % (t0, x))
    e("v_rndne_f32 v%d, v%d" % (t1, t0))
    e("v_sub_f32 v%d, v%d, v%d" % (t2, t0, t1))
    e("s_mov_b32 s%d, 0x3fb8aa3b" % ST)
    e("v_fma_f32 v%d, v%d, s%d, -v%d" % (t0, x, ST, t0))
    e("v_fmac_f32 v%d, 0x32a5705f, v%d" % (t0, x))
    e("v_add_f32 v%d, v%d, v%d" % (t0, t2, t0))
    e("v_cvt_i32_f32 v%d, v%d" % (t1, t1))
    e("v_exp_f32 v%d, v%d" % (t0, t0))
    e("v_cmp_ngt_f32 vcc, 0xc2ce8ed0, v%d" % x)
    e("v_ldexp_f32 v%d, v%d, v%d" % (t0, t0, t1))
    e("v_cndmask_b32 v%d, 0, v%d, vcc" % (t0, t0))
    e("v_cmp_nlt_f32 vcc, 0x42b17218, v%d" % x)
    e("v_mov_b32 v%d, 0x7f800000" % t2)
    e("v_cndmask_b32 v%d, v%d, v%d, vcc" % (t0, t2, t0))
    e("v_cndmask_b32_e64 v%d, v%d, v%d, %%[mev]" % (t0, x, t0))
    e("s_mov_b64 exec, %[m16]")
    e("ds_write_b32 %%[wvg], v%d offset:%d" % (t0, LGOFF))
    e("s_mov_b64 exec, %[ex]")
    e("%d:" % lbl)

def R(base, r): return "v%d" % (base + r)
def Rx(base, h): return "v[%d:%d]" % (base + 4 * h, base + 4 * h + 3)
def steps():
    S, K = A, B
    def load_k(tt, dst):
        issue("k0_%d" % tt, "ds_read_b128 %s, %%[vk] offset:%d" % (Rx(dst, 0), tt * 512))
        issue("k1_%d" % tt, "ds_read_b128 %s, %%[vk] offset:%d" % (Rx(dst, 1), tt * 512 + 256))
    def load_vg(tt):
        issue("v_%d" % tt, "ds_read_b32 v%d, %%[vv] offset:%d" % (VR, LVOFF + tt * CPP * 4))
        issue("g_%d" % tt, "ds_read_b64 v[%d:%d], %%[vg] offset:%d" % (G0, G1, LGOFF + tt * 8))
    def load_q(tt):
        issue("q0_%d" % tt, "ds_read_b128 %s, %%[vk] offset:%d" % (Rx(Q, 0), QOFF + tt * 512))
        issue("q1_%d" % tt, "ds_read_b128 %s, %%[vk] offset:%d" % (Rx(Q, 1), QOFF + tt * 512 + 256))
    load_k(0, K); load_vg(0); load_q(0)
    for tt in range(TC):
        wait("k0_%d" % tt)
        e("v_fma_f32 v%d, %s, %s, 0" % (KV, R(K, 0), R(S, 0)))
        for r in range(1, 8):
            if r == 4: wait("k1_%d" % tt)
            e("v_fmac_f32 v%d, %s, %s" % (KV, R(K, r), R(S, r)))
        for sh in (8, 4, 2, 1):
            e("s_nop 1")
            e("v_add_f32_dpp v%d, v%d, v%d row_ror:%d row_mask:0xf bank_mask:0xf bound_ctrl:1" % (KV, KV, KV, sh))
        wait("g_%d" % tt)
        e("v_fma_f32 v%d, -v%d, v%d, v%d" % (KV, G0, KV, VR))
        e("v_mul_f32 v%d, v%d, v%d" % (KV, G1, KV))
        for r in range(8):
            e("v_mul_f32 %s, %s, v%d" % (R(K, r), R(K, r), KV))
            e("v_fmac_f32 %s, v%d, %s" % (R(K, r), G0, R(S, r)))
        if tt + 1 < TC:
            load_k(tt + 1, S); load_vg(tt + 1)
        wait("q0_%d" % tt)
        e("v_fma_f32 v%d, %s, %s, 0" % (AT, R(Q, 0), R(K, 0)))
        for r in range(1, 8):
            if r == 4: wait("q1_%d" % tt)
            e("v_fmac_f32 v%d, %s, %s" % (AT, R(Q, r), R(K, r)))
        if tt + 1 < TC:
            load_q(tt + 1)
        for sh in (8, 4, 2, 1):
            e("s_nop 1")
            e("v_add_f32_dpp v%d, v%d, v%d row_ror:%d row_mask:0xf bank_mask:0xf bound_ctrl:1" % (AT, AT, AT, sh))
        e("s_lshl_b64 %%[msk], %%[mb], %d" % tt)
        e("v_cndmask_b32_e64 v%d, v%d, v%d, %%[msk]" % (RES, RES, AT))
        S, K = K, S
    assert S == A and not pend

e("s_waitcnt vmcnt(0) lgkmcnt(0)")
fetch()
e("s_waitcnt vmcnt(0)")
stage(1)
e("v_sub_u32 %%[wk], %%[wk], s%d" % SD); e("v_sub_u32 %%[wvg], %%[wvg], s%d" % SD)   # writes: next buffer (SD = -BUF at start)
e("3:")
e("s_waitcnt lgkmcnt(0)")
e("s_barrier")
e("s_cmp_gt_u32 s%d, 1" % SN); e("s_cbranch_scc0 4f")
fetch()
e("4:")
steps()
e("v_mul_f32 v%d, %%[scale], v%d" % (RES, RES))
e("s_mov_b64 exec, %[mlo8]")
e("global_store_dword %%[oso], v%d, s[%d:%d]" % (RES, SSO, SSO + 1))
e("s_mov_b64 exec, %[ex]")
add64(SSO, "%[dv]")
e("s_cmp_gt_u32 s%d, 1" % SN); e("s_cbranch_scc0 5f")
e("s_waitcnt vmcnt(1)")   # the fetched loads, not the store just issued
stage(6)
e("5:")
e("s_sub_i32 s%d, 0, s%d" % (SD, SD))
for r in ("vk", "vv", "vg"): e("v_add_u32 %%[%s], %%[%s], s%d" % (r, r, SD))
for r in ("wk", "wvg"): e("v_sub_u32 %%[%s], %%[%s], s%d" % (r, r, SD))
e("s_sub_u32 s%d, s%d, 1" % (SN, SN))
e("s_cmp_lg_u32 s%d, 0" % SN)
e("s_cbranch_scc1 3b")
e("s_waitcnt vmcnt(0) lgkmcnt(0)")

out.insert(0, "s_mov_b64 %[ex], exec")
print("// generated by scan9_asm.py %d: the full chunks of k_gdn_pf_scan_c9 (BUF %d)" % (P, BUF))
print("#define G9_SCAN_C9_BUF %d" % BUF)
print("#define G9_SCAN_C9_ASM \\")
for l in out:
    print('    "%s\\n" \\' % l)
print("    \"\"")
print("#define G9_SCAN_C9_PINNED " + ", ".join('"+{v%d}"(m[%d])' % (A + r, r) for r in range(8)) +
      ', "+{s%d}"(bk0), "+{s%d}"(bk1), "+{s%d}"(bq0), "+{s%d}"(bq1), "+{s%d}"(bv0), "+{s%d}"(bv1), "+{s%d}"(bg0), "+{s%d}"(bg1), "+{s%d}"(bs0), "+{s%d}"(bs1), "+{s%d}"(nfull), "+{s%d}"(sd)'
      % (SK, SK + 1, SQ, SQ + 1, SVV, SVV + 1, SG, SG + 1, SSO, SSO + 1, SN, SD))
print("#define G9_SCAN_C9_CLOBBERS " + ", ".join('"v%d"' % r for r in range(B, P + NV)) + ', "s%d", "s%d", "vcc", "memory"' % (ST, ST + 1))

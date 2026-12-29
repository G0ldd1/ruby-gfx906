// Two-card exchanges partly over P2P (G9_RS_P2P=1, default off), included by tsplit.inc after TsComm (inside namespace g9).
//
// On a pair where one card has a fixed 16 GB BAR only one card ("B") reaches the other's ("A") VRAM, and hipMemcpyPeer
// segfaults. With the switch on, B's half of every TsComm exchange and B's flags live in A's VRAM instead of pinned host
// memory: B's kernels write them over PCIe as before, and A's kernels poll and read them in their own memory instead of
// reading host memory over the link. A's half and A's flags stay in host memory (B reads them there as today).
// Only pointers change (dbuf, dfl, rb, rf of rank B, as both cards see them): every kernel, slot, sequence number, deadline,
// byte and sum order is the host path's. Covers TsComm::sum and ::join (k_ts_sum, k_rs_join), the fold and the fused GDN
// joins (rs_fold.inc, rs_gdn.inc: k_rsg_head, k_rsg_ver), k_ffn / k_ffn2 / k_ffn3's xswap and k_rs_out (rb / rf).
// The copy-engine path of join (G9_RS_DMA) still moves both halves through host memory (buf[], host pointers), with B's flags
// in A's VRAM; rs_pf.inc keeps its own buffers.
// Ordering is the host path's: B writes the data, __threadfence_system, then the flag (release, system scope); A polls the
// flag with a volatile / system-scope acquire load and reads the data after a system fence. The buffers are uncached device
// memory (fine-grained if uncached is refused), so A's L2 never holds a line that B's writes over PCIe have made stale.
// =0: nothing here runs. Neither card reaching the other: one line, the host path.
inline void TsComm::p2p_init() {
    const char * e = getenv("G9_RS_P2P");
    if (e && !atoi(e)) return;   // on by default (micro 1216-034648: MTP 4 +1.3 % both texts, same text); =0: host path
    int can[2] = {0, 0};
    for (int r = 0; r < 2; ++r)
        if (dev[0] == dev[1] || hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) { (void) hipGetLastError(); can[r] = 0; }
    auto host = [&](const char * why) {
        fprintf(stderr, "g9: G9_RS_P2P: %s (can-access-peer %d->%d %d, %d->%d %d): exchanges through host memory\n", why, dev[0], dev[1], can[0],
                dev[1], dev[0], can[1]);
        G9_CK(hipSetDevice(dev[0]));
    };
    if (!can[0] && !can[1]) return host("neither card reaches the other's memory");
    const int b = can[1] ? 1 : 0, a = b ^ 1;   // B: the rank whose card reaches the other's (rank 1 when both do)
    G9_CK(hipSetDevice(dev[b]));
    const hipError_t pe = hipDeviceEnablePeerAccess(dev[a], 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); return host("peer access refused"); }
    (void) hipGetLastError();
    G9_CK(hipSetDevice(dev[a]));
    const size_t nb = 2 * slot_floats() * 4, nf = (size_t) 2 * TS_NB * TS_FS * 4, nr = RS_INTS * 4, nrf = RS_FLAGS * 4;
    void * p = nullptr;
    const char * kind = "uncached";
#ifdef hipDeviceMallocUncached
    if (hipExtMallocWithFlags(&p, nb + nf + nr + nrf, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
    if (!p) {
        kind = "fine-grained";
        if (hipExtMallocWithFlags(&p, nb + nf + nr + nrf, hipDeviceMallocFinegrained) != hipSuccess) { (void) hipGetLastError(); return host("no fine-grained memory"); }
    }
    G9_CK(hipMemset(p, 0, nb + nf + nr + nrf));   // flags and sequence numbers start at 0 as the host buffers' (k_ffn2's flags live in rb)
    G9_CK(hipDeviceSynchronize());
    p2p_mem = p; p2p_dev = dev[a]; p2p_b = b;
    char * c = (char *) p;
    for (int r = 0; r < 2; ++r) {   // the same address on both cards (B maps A's memory at A's addresses)
        dbuf[r][b] = (float *) c;
        dfl[r][b] = (int *) (c + nb);
        rb[r][b] = (int *) (c + nb + nf);
        rf[r][b] = (int *) (c + nb + nf + nr);
    }
    fprintf(stderr, "g9: G9_RS_P2P: rank %d (card %d) writes its halves and flags into card %d's VRAM (%s; can-access-peer %d->%d %d, %d->%d %d)\n", b,
            dev[b], dev[a], kind, dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
    G9_CK(hipSetDevice(dev[0]));
}
inline void TsComm::p2p_free() {
    if (!p2p_mem) return;
    (void) hipSetDevice(p2p_dev);
    (void) hipFree(p2p_mem);
    p2p_mem = nullptr;
}

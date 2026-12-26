// CPU only. Link the real layout builder and the matching ggml type table.
#include "ids2_static.h"
#include <cassert>
#include <cstdio>
#include <limits>
using namespace g9;
int main() {
    using namespace ids2_static;
    const auto l = v4_layout(GGML_TYPE_Q6_K, 2048, 512, 256);
    int mutations = 0, addresses = 0;
    auto reject = [&](V4Layout bad) {
        assert(!eligible(l,bad,8,0,512) && !eligible(bad,l,8,0,512));
        mutations += 2;
    };
#define CHANGE(field,value) do { auto b=l; b.field=value; reject(b); } while (0)
    CHANGE(type,GGML_TYPE_Q5_K); CHANGE(K,4096); CHANGE(N,256); CHANGE(n_mat,255);
    CHANGE(blck,32); CHANGE(bs,211); CHANGE(g,1); CHANGE(W,104); CHANGE(nsb_full,5);
    CHANGE(rem,1); CHANGE(W_tail,1); CHANGE(n_rg,7); CHANGE(rg_bytes,0);
    CHANGE(mat_bytes,1); CHANGE(bytes,0); CHANGE(row,true); CHANGE(r11,true);
    CHANGE(row_bytes,210); CHANGE(r4,1); CHANGE(cut,2);
#undef CHANGE
    for (int n : {-1,0,1,7,9,63,65,72,std::numeric_limits<int>::max()})
        assert(!eligible(l,l,n,64,512));
    for (int n=8; n<=64; n+=8) {
        int step = n==8 ? 0 : int(l.K/32);
        assert(eligible(l,l,n,step,l.N));
        assert(!eligible(l,l,n,step+1,l.N) && !eligible(l,l,n,step,l.N+1));
        for (int i=0;i<2*n;++i) {
            int z=i%n;
            for (int id : {0,1,127,255,255}) {
                size_t off = size_t(id)*matrix_bytes;
                assert(off == size_t(id)*l.mat_bytes && off+matrix_bytes<=l.bytes);
                assert(z*input_step(n)==z*step && z*rows==z*l.N);
                assert((i>=n)==(i/n==1) && z==(i>=n?i-n:i));
                ++addresses;
            }
        }
    }
    printf("PASS %d descriptor mutations, %d address cases, widths 1..8\n", mutations, addresses);
}

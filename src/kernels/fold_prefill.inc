// Each workgroup shares one 32-key tile between 64 queries. Each
// 16-lane subgroup computes four rows, owning two logits per row per lane.
// K and Q use XOR swizzles, V pairs adjacent tokens for gfx906 fdot2.
typedef _Float16 FoldPair __attribute__((ext_vector_type(2)));
template<int D>
__global__ void __launch_bounds__(256,1) gqa_prefill_fold_lds(
        FoldTileView view, const void *q, void *out, int T, int H, int G, float scale,
        const void *gate, const float *sink, const float *rel, int extent,
        size_t half_stride, const int *positions, int top, int offset) {
    constexpr int W=16, R=32, N=D/W, Q=64;
    __shared__ _Float16 keys[R][D], queries[Q][D], values[R/2][D][2];
    const int tid=threadIdx.x, lane=tid%W, hk=blockIdx.x, group=tid/W;
    const int start=blockIdx.y*Q;
    const int count=positions ? top : view.past+offset+min(T,(start+Q-1)/G+1);
    const int rows=positions ? G : T*G;
    float mx[4],sum[4],acc[4][N]={};
    for (int r=0;r<4;++r) {
        const int row=start+group*4+r;
        const int t=positions ? int(blockIdx.z) : min(row/G,T-1), h=hk*G+row%G;
        const size_t src=half_stride ? ((size_t(hk)*T+t)*G+row%G)*D : (size_t(t)*H+h)*D;
        for (int j=lane;j<D;j+=W)
            queries[group*4+r][j^(group*2)] = half_stride ? __half2float(((const __half*)q)[src+j])
                                                         : ((const float*)q)[src+j];
        mx[r]=sink ? sink[h] : -INFINITY;
        sum[r]=sink && lane==0 ? 1.f : 0.f;
    }
    for (int base=0;base<count;base+=R) {
        __syncthreads();
#pragma unroll 1
        for (int i=tid;i<R*D;i+=256) {
            const int r=i/D, col=i%D, index=min(count-1,base+r);
            const int p=positions ? positions[size_t(blockIdx.z)*top+index] : index;
            float x,y;
            view.load(p,hk*(D/view.d)+col/view.d,col%view.d,x,y);
            keys[r][col^((r/2)*2)]=x;
            values[r/2][col][r%2]=y;
        }
        __syncthreads();
        float scores[4][2]={};
#pragma unroll 4
        for (int j=0;j<D/2;++j) {
            FoldPair kv[2];
#pragma unroll
            for (int i=0;i<2;++i)
                kv[i]=reinterpret_cast<const FoldPair*>(keys[2*lane+i])[j^lane];
#pragma unroll
            for (int r=0;r<4;++r) {
                const FoldPair a=reinterpret_cast<const FoldPair*>(queries[group*4+r])[j^group];
#pragma unroll
                for (int i=0;i<2;++i)
                    scores[r][i]=__builtin_amdgcn_fdot2(a,kv[i],scores[r][i],false);
            }
        }
        FoldPair weight[4];
#pragma unroll
        for (int r=0;r<4;++r) {
            const int row=start+group*4+r;
            const int t=positions ? int(blockIdx.z) : min(row/G,T-1), h=hk*G+row%G;
            for (int i=0;i<2;++i) {
                const int key=base+2*lane+i, dist=view.past+offset+t-key;
                float val=scores[r][i]*scale;
                if (rel && dist>=0 && dist<extent) val+=rel[(size_t(t)*H+h)*extent+dist];
                scores[r][i]=key<count && (positions || dist>=0) ? val : -INFINITY;
            }
            float next=fmaxf(mx[r],fmaxf(scores[r][0],scores[r][1]));
            for (int x=1;x<W;x*=2) next=fmaxf(next,__shfl_xor(next,x,W));
            const float alpha=expf(mx[r]-next);
            mx[r]=next;
            const float a=expf(scores[r][0]-next), b=expf(scores[r][1]-next);
            weight[r]=FoldPair{(_Float16)(a*32768.f),(_Float16)(b*32768.f)};
            sum[r]=sum[r]*alpha+a+b;
#pragma unroll
            for (int j=0;j<N;++j) acc[r][j]*=alpha;
        }
#pragma unroll 1
        for (int i=0;i<W;++i) {
            FoldPair w[4];
#pragma unroll
            for (int r=0;r<4;++r) {
                unsigned u=__shfl(__builtin_bit_cast(unsigned,weight[r]),i,W);
                w[r]=__builtin_bit_cast(FoldPair,u);
            }
#pragma unroll
            for (int j=0;j<N;++j) {
                const FoldPair v=*reinterpret_cast<const FoldPair*>(values[i][j*W+lane]);
#pragma unroll
                for (int r=0;r<4;++r) acc[r][j]=__builtin_amdgcn_fdot2(w[r],v,acc[r][j],false);
            }
        }
    }
    for (int r=0;r<4;++r) {
        const int row=start+group*4+r;
        if (row>=rows) return;
        const int t=positions ? int(blockIdx.z) : row/G, h=hk*G+row%G;
        const size_t dest=(size_t(t)*H+h)*D;
        for (int x=1;x<W;x*=2) sum[r]+=__shfl_xor(sum[r],x,W);
        const float norm=(1.f/32768.f)/sum[r];
        for (int j=0;j<N;++j) {
            const int i=j*W+lane;
            float value=acc[r][j]*norm;
            if (gate) {
                float g=half_stride ? __half2float(((const __half*)gate)[t*half_stride+h*D+i])
                                    : ((const float*)gate)[dest+i];
                value/=1.f+expf(-g);
            }
            if (half_stride) ((__half*)out)[dest+i]=__float2half(value);
            else ((float*)out)[dest+i]=value;
        }
    }
}

void FoldTileView::attend(const void *q, void *out, int T, int H, int HK, int D, float scale,
                          hipStream_t stream, const void *gate, const float *sink, const float *rel,
                          int extent, size_t half_stride, const int *positions, int top, int offset) const {
    const int G=H/HK;
    const dim3 grid(HK,((positions ? 1 : T)*G+63)/64,positions ? T : 1);
    if (D!=128 && D!=256) throw std::runtime_error("Unsupported Fold prefill dimension");
    auto kernel=D==128 ? gqa_prefill_fold_lds<128> : gqa_prefill_fold_lds<256>;
    kernel<<<grid,256,0,stream>>>(*this,q,out,T,H,G,scale,gate,sink,rel,extent,half_stride,positions,top,offset);
}

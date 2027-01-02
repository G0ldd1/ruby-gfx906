#pragma once
#include <stddef.h>
#include <stdint.h>
#if !defined(__x86_64__) && !defined(_M_X64)
#error "state_tx requires an x86-64 SysV callback"
#endif
#if defined(_WIN32)
# if defined(__clang__) || defined(__GNUC__)
#  define Q4_TX_SYSV __attribute__((sysv_abi))
# else
#  error "Use an ABI-aware compiler on Windows, or Linux x86-64"
# endif
#else
# define Q4_TX_SYSV
#endif
namespace q4tx {
constexpr uint32_t ABI=0x00015354u;
constexpr uint64_t MASK=0x7777777777ull;
enum Kind:uint32_t {VERIFY=1,PROMPT=2,CANCEL=3,RESET=4};
enum Strategy:uint32_t {NATIVE=0,R17=1,SEPARATE=2};
enum Op:uint32_t {CHECK=1,COMMIT_NATIVE=2,FUSED_R17=3,GDN=4,PLE_HIST=5,
                  HOST_PLE=6,PUBLISH=7,DROP_N=8,RESET_MODEL=9,AUDIT=10};
struct Request {
    uint32_t abi,bytes,kind,strategy;
    uint64_t generation,recurrent_mask;
    uint32_t capacity,past,last_n,advance,qst,pcp;
    int32_t previous[2],input[8],target[8];
    uint32_t remaining,eog_mask,visible,done;
};
struct Plan {
    uint64_t generation,recurrent_mask;
    uint32_t kv_first,kv_written_end,kv_end,last_n_after;
    uint32_t pool_first,pool_written_end,pool_end,selected_rows;
    uint32_t pin,pout,pcp_in,pcp_out;
    int32_t history[2];
    uint32_t conv_keep_old,conv_qkv_first,ple_keep_old,ple_pn_first;
    uint32_t hidden_rows,pair_pos;
    int32_t next_id;
    uint32_t h_row_bytes,grid_x,grid_y;
};
struct Receipt {
    Plan plan;
    uint32_t complete_mask,failed_op;
    int32_t native_status;
    uint32_t needs_reset;
};
using Callback=int32_t(Q4_TX_SYSV *)(void*,uint32_t,const Request*,const Plan*);
static_assert(sizeof(Request)==144 && offsetof(Request,generation)==16 &&
              offsetof(Request,previous)==56 && offsetof(Request,input)==64 &&
              offsetof(Request,target)==96 && offsetof(Request,remaining)==128);
static_assert(sizeof(Plan)==112 && offsetof(Plan,history)==64 &&
              offsetof(Plan,hidden_rows)==88 && offsetof(Plan,next_id)==96);
static_assert(sizeof(Receipt)==128 && offsetof(Receipt,complete_mask)==112);
extern "C" int32_t Q4_TX_SYSV mi50_q4_tx_plan_v1(const Request*,Plan*);
extern "C" int32_t Q4_TX_SYSV mi50_q4_tx_v1(const Request*,Receipt*,void*,Callback);
inline Request request(Kind kind,Strategy strategy,uint64_t generation) {
    Request x{};
    x.abi=ABI;x.bytes=sizeof(x);x.kind=kind;x.strategy=strategy;
    x.generation=generation;x.recurrent_mask=MASK;x.capacity=147456;
    return x;
}
// For a local lambda whose body has private access inside a Qwen35 member.
// No exception may cross into Rust.
template<class F> int32_t Q4_TX_SYSV bridge(void* handle,uint32_t op,const Request* r,const Plan* p) noexcept {
    try{return (*static_cast<F*>(handle))(Op(op),*r,*p);}
    catch(...){return -96;}
}
template<class F> int run(const Request &r, Receipt &out, F &fn){
    return mi50_q4_tx_v1(&r,&out,&fn,&bridge<F>);
}
}
#undef Q4_TX_SYSV

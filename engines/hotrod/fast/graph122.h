#pragma once
#include <stdint.h>
#include <stddef.h>
#include <cstdio>
#include <stdexcept>
using REvent122=int32_t(*)(void*,uint32_t,uint32_t,uint32_t);
struct RGraph122{
 uint32_t abi,phase,past,width,capacity; int32_t ple;uint64_t recurrent;
 void *handle;REvent122 event;uint32_t receipt[16];
};
static_assert(sizeof(RGraph122)==112&&offsetof(RGraph122,handle)==32&&offsetof(RGraph122,receipt)==48);
extern "C" int32_t mi50_graph_v2(RGraph122*);
template<class F> static void visit122(RGraph122 &g,F &fn){
 g.handle=&fn;
 g.event=+[](void*p,uint32_t op,uint32_t layer,uint32_t shape) noexcept ->int32_t{
  try{return (*static_cast<F*>(p))(int(op),int(layer),int(shape));}
  catch(const std::exception&e){fprintf(stderr,"RUST122 op=%u layer=%u reason=%s\n",op,layer,e.what());return -96;}
  catch(...){return -97;}
 };
 int status=mi50_graph_v2(&g);
 g.handle=nullptr;g.event=nullptr;
 if(status){fprintf(stderr,"RUST122 phase=%u pos=%u n=%u error=%d\n",g.phase,g.past,g.width,status);throw std::runtime_error("Rust graph refused transaction");}
 for(int i=0;i<16;i++){
  const unsigned shape[]={0,1,40,30,10,40,40,1,1,0,0,0,0,0,0,0};
  if(g.receipt[i]!=(g.phase==3?unsigned(i>=9):shape[i]))throw std::runtime_error("Rust graph coverage");
 }
}

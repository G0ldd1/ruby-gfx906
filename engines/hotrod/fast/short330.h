#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
namespace g9 { namespace short330 {
int mode();   // G9_SHORT330: 0 off, 1 on, 2 proof (the full read as well, compared)
int cap();int keep();void explain(int n,int id,float exact,hipStream_t s);
void run(const uint32_t* tab,const uint8_t* W,const float* x,const void* y,int n,hipStream_t s);
void draft(const uint32_t* tab,const uint8_t* W,const float* x,int* ids,hipStream_t s);
// G9_DRAFT_NEAR=1: ids of everyday scripts (Latin, Greek, signs, drawing characters, emoji) in the first groups of the table
void near_build(const std::vector<std::string>& words,uint32_t* tab,hipStream_t s);
bool near_on();void near_seen(const int32_t* toks,int n);   // the words the guesser is fed
int draft_groups();   // how many groups of 256 the next guess scans
bool landed();   // the last run's answers have all reached host memory
void collect(int n,float* hv,int* hi,int* len);   // after the stream is done: the two best of each input, and the lists' lengths
struct Seen { int n=0; long runs=0,rows=0,over=0,bad_id=0,bad_bits=0,longest=0,total=0; };
}}

// G9_POLL330: bit 0 the drafter's pick, bit 1 the verify pass's answers: watched in host memory instead of waiting for the stream to end.
// Each is written by the last kernel queued, on a stream that runs in order, so everything before it has finished.
#include <atomic>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <immintrin.h>
namespace g9 {
inline int poll330(){static const int m=getenv("G9_POLL330")?atoi(getenv("G9_POLL330")):0;return m;}
constexpr uint32_t EMPTY330=0xffc5a5a5u;   // a NaN no score has and no id is
inline bool filled330(const void* p,int n){const volatile uint32_t* w=(const volatile uint32_t*)p;for(int i=0;i<n;++i)if(w[i]==EMPTY330)return false;return true;}
template<class F> bool spin330(F ready){   // false: 50 ms went by, wait the ordinary way
    const auto t=std::chrono::steady_clock::now();
    for(;;){
        for(int i=0;i<256;++i){if(ready()){std::atomic_thread_fence(std::memory_order_acquire);return true;}_mm_pause();}
        if(std::chrono::steady_clock::now()-t>std::chrono::milliseconds(50))return false;
    }
}
}

// G9_CLK330=1: where one drafted token's time goes on the host, printed at exit
#include <cstdio>
namespace g9 {
struct Clk330 {
    bool on=getenv("G9_CLK330")!=nullptr;double t0=0,v[6]={};int at=9;std::vector<float> all[6];
    static double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    void mark(int k){if(!on)return;const double t=now();if(k==0){at=0;t0=t;return;}if(at!=k-1)return;at=k;v[k]=t-t0;t0=t;if(k==5&&v[1]<1000)for(int i=1;i<6;++i)all[i].push_back((float)v[i]);}
    ~Clk330(){if(!on)return;const char* w[]={"","pick to next step","embed row","upload","launches","wait for the answer"};
        for(int i=1;i<6;++i){auto&x=all[i];if(x.empty())return;std::sort(x.begin(),x.end());fprintf(stderr,"CLK330 %-20s n %zu  10%% %.1f  median %.1f  90%% %.1f us\n",w[i],x.size(),x[x.size()/10],x[x.size()/2],x[x.size()*9/10]);}}
};
inline Clk330 clk330;
}

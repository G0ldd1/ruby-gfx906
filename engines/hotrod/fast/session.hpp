#pragma once
#include "state_tx.h"
#include <stdexcept>
namespace q4tx {
// The current Qwen35 member supplies a captureless callback with private access.
// There is no persistent pointer to a stack frame and no change to Qwen35 layout.
struct Binding {
    void *owner;
    int (*execute)(void*,Request,Receipt&,uint64_t&);
};
extern "C" Binding *mi50_tx_binding_v1() noexcept;
struct Session {
    uint64_t serial=0,live=0;
    Binding *link;
    Request open{};
    Plan prior{};
    bool seeded=false, poisoned=false, attempted_reset=false;
    unsigned prompts=0,commits=0,drops=0,hidden=0,selected=0;
    int32_t visible[8]={};
    unsigned emitted=0,count=0;
    bool bound=false,closed=false;
    int32_t expect_id=-1;
    unsigned left=0;
    void bind_seed(int32_t id,bool eog,unsigned cap){
        if(!seeded || bound || live || poisoned || id<0 || id>=248320 ||
           !cap || cap>2500 || prior.kv_end>147456u-16u-cap)
            throw std::runtime_error("tx invalid output seed");
        bound=true;closed=eog||cap==1;expect_id=id;left=cap-unsigned(!eog);
    }
    explicit Session(void *owner):link(mi50_tx_binding_v1()){
        if(!owner || !link || link->owner)throw std::runtime_error("tx nested owner");
        *link={owner,nullptr};
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    ~Session(){*link={};}
    void begin(Kind kind,int past,int n,const int32_t *ids,const int32_t *before=nullptr){
        if(live || poisoned || !ids || n<1 || n>8 || past<0 || past>147456-n ||
           emitted!=count || !link->owner || serial==UINT64_MAX)
            throw std::runtime_error("tx invalid begin");
        if(kind==PROMPT){
            if(seeded || n!=1 || past<9 || past>147456-18 || !before)
                throw std::runtime_error("tx unexpected seed");
        }else if((kind!=CANCEL && kind!=VERIFY) || !seeded ||
                 !bound || closed || (kind==VERIFY && ids[0]!=expect_id) ||
                 past!=int(prior.kv_end) || n<2 || past>147456-16)
            throw std::runtime_error("tx verifier precondition");
        live=++serial;
        open=request(kind,NATIVE,live);
        open.past=uint32_t(past);
        open.last_n=uint32_t(n);
        open.pcp=kind==PROMPT?0u:prior.pcp_out;
        for(int i=0;i<2;++i)open.previous[i]=kind==PROMPT?before[i]:prior.history[i];
        for(int i=0;i<n;++i)open.input[i]=ids[i];
        if(kind==PROMPT)open.advance=1;
    }
    void finish(Kind kind){
        if(!live || poisoned || open.kind!=kind || !link->execute)
            throw std::runtime_error("tx stale call");
        Receipt result{};
        const int status=link->execute(link->owner,open,result,live);
        const uint32_t ops=(1u<<CHECK)|(1u<<(kind==CANCEL?DROP_N:COMMIT_NATIVE))|(1u<<AUDIT);
        if(status || live || result.needs_reset || result.failed_op || result.native_status ||
           result.complete_mask!=ops || result.plan.generation!=open.generation ||
           result.plan.pcp_in!=open.pcp || result.plan.hidden_rows!=open.advance ||
           result.plan.kv_end!=open.past+open.advance ||
           result.plan.pcp_out!=(open.pcp^unsigned(kind!=CANCEL))){
            poisoned=true;
            throw std::runtime_error("tx receipt or callback failed");
        }
        prior=result.plan;
        if(kind==PROMPT){seeded=true;++prompts;}
        if(kind==CANCEL)++drops;
        if(kind==VERIFY){
            closed=open.done!=0;expect_id=prior.next_id;left-=open.visible;
            ++commits;hidden+=open.advance;selected+=prior.selected_rows;
            count=open.visible;emitted=0;
            for(unsigned j=0;j<count;++j)visible[j]=open.target[j];
        }
    }
    template<class Eog> void verify(unsigned advance,unsigned remaining,unsigned nvisible,
                                    bool done,const int32_t *target,Eog is_eog){
        if(!live || open.kind!=VERIFY || !target || open.last_n>8 || remaining!=left)
            throw std::runtime_error("tx bad verifier");
        open.advance=advance;open.remaining=remaining;open.visible=nvisible;open.done=unsigned(done);
        for(unsigned i=0;i<open.last_n;i++){
            open.target[i]=target[i];
            open.eog_mask|=uint32_t(bool(is_eog(target[i])))<<i;
        }
        finish(VERIFY);
    }
    bool publish(int id) {
        if(live || poisoned || emitted>=count || visible[emitted]!=id){poisoned=true;return false;}
        ++emitted;return true;
    }
    bool reset() noexcept {
        if(attempted_reset || !link->execute || serial==UINT64_MAX)return false;
        attempted_reset=true;poisoned=true;live=++serial;
        Request r=request(RESET,NATIVE,live);
        Receipt result{};
        try{
            if(link->execute(link->owner,r,result,live)!=0 || result.needs_reset ||
               result.complete_mask!=((1u<<CHECK)|(1u<<DROP_N)|(1u<<RESET_MODEL)|(1u<<AUDIT)) ||
               result.plan.generation!=r.generation || live)return false;
        }catch(...){return false;}
        prior={};open={};bound=closed=false;left=0;expect_id=-1;seeded=false;emitted=count=0;
        prompts=commits=drops=hidden=selected=0;
        attempted_reset=poisoned=false;
        return true;
    }
    void abort_request() noexcept{
        if(!attempted_reset)(void)reset();
        poisoned=true;attempted_reset=true; // terminal even after successful cleanup
    }
};
struct Guard {
    Session &tx;
    bool released=false;
    ~Guard(){if(!released)tx.abort_request();}
};
}

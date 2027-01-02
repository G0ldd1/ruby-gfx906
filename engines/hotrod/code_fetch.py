# selfasm.py IN.s OUT.s: every kernel's first groups ask for the kernel's own machine code as data before anything else.
# Uses three registers above the kernel's own and vcc; nothing the kernel computes changes.
import re,sys
t=open(sys.argv[1]).read();only=sys.argv[3].split(',') if len(sys.argv)>3 else None
done=skip=0;why={};waits=[]
def alloc(n):return (max(n,1)+3)//4*4
for m in list(re.finditer(r'\t\.amdhsa_kernel (\S+)\n(.*?)\t\.end_amdhsa_kernel',t,re.S)):
    n,b=m[1],m[2]
    g=lambda k,d=None:(lambda r:r[1] if r else d)(re.search(r'\.amdhsa_'+k+r' (\S+)',b))
    i=t.index('\n'+n+':');c=re.search(r'codeLenInByte = (\d+)',t[i:]);size=int(c[1]) if c else 0
    v=g('next_free_vgpr');u=g('user_sgpr_count')
    def no(r):
        global skip;skip+=1;why.setdefault(r,[]).append(n)
    if size<512:no('small');continue
    if not (v or '').isdigit():
        r=re.search(r'; NumVgprs: (\d+)',t[i:]);v=r[1] if r else None
    if v is None or u is None or not u.isdigit() or g('system_sgpr_workgroup_id_x','1')!='1':no('layout');continue
    v,u=int(v),int(u)
    occ=lambda n:min(10,256//alloc(n))
    # no room for three more without fewer waves at once: group 0 borrows the top three, which hold nothing yet, and waits
    wait=v+3>256 or occ(v+3)<occ(v)
    if wait and v<8:no('few registers');continue
    top=v if wait else v+3
    a,b1,d=top-3,top-2,top-1;k=min((size+4095)//4096,12)
    s=[f'\ts_cmp_gt_u32 s{u}, {0 if wait else 3}',f'\ts_cbranch_scc1 .Lself330_{done}','\ts_getpc_b64 vcc',f'\tv_mov_b32_e32 v{b1}, vcc_hi',f'\tv_mbcnt_lo_u32_b32 v{a}, -1, 0',f'\tv_mbcnt_hi_u32_b32 v{a}, -1, v{a}',
       f'\tv_lshlrev_b32_e32 v{a}, 6, v{a}',f'\tv_add_co_u32_e32 v{a}, vcc, vcc_lo, v{a}',f'\tv_addc_co_u32_e32 v{b1}, vcc, 0, v{b1}, vcc']
    # vcc_lo is read before the carry is written, in the same instruction
    for q in range(k):
        s.append(f'\tglobal_load_dword v{d}, v[{a}:{b1}], off')
        if q<k-1:s+=[f'\tv_add_co_u32_e32 v{a}, vcc, 0x1000, v{a}',f'\tv_addc_co_u32_e32 v{b1}, vcc, 0, v{b1}, vcc']
    if wait:s.append('\ts_waitcnt vmcnt(0)');waits.append(n)
    s.append(f'.Lself330_{done}:')
    e=t.index('\n',i+1)+1;t=t[:e]+'\n'.join(s)+'\n'+t[e:]
    j=t.index('\t.amdhsa_kernel '+n+'\n');z=t.index('\t.end_amdhsa_kernel',j);h=t[j:z]
    h2=re.sub(r'(\.amdhsa_next_free_vgpr) \S.*',r'\1 %d'%top,h);h2=re.sub(r'(\.amdhsa_reserve_vcc) 0',r'\1 1',h2)
    assert wait or h2!=h;t=t[:j]+h2+t[z:];done+=1
import os
for rule in filter(None,os.environ.get('PAD330','').split(';')):   # NAMEPART:REGISTERS;...  more registers = fewer waves at once
    q,c=rule.rsplit(':',1);k=0
    for m in list(re.finditer(r'\t\.amdhsa_kernel (\S+)\n',t)):
        if q not in m[1]:continue
        j=t.index('\t.amdhsa_kernel '+m[1]+'\n');z=t.index('\t.end_amdhsa_kernel',j);h=t[j:z];v=int(re.search(r'next_free_vgpr (\d+)',h)[1])
        if v<int(c):t=t[:j]+re.sub(r'(next_free_vgpr) \d+',r'\1 '+c,h)+t[z:];k+=1
    print('padded',q,c,k)
open(sys.argv[2],'w').write(t)
print('kernels patched',done,'of them waiting',len(waits),'left',{k:len(v) for k,v in why.items()})
for k,v in why.items():
    if k!='small':print(k,' '.join(re.sub(r'^_ZN2g9','',x)[:44] for x in v[:60]))

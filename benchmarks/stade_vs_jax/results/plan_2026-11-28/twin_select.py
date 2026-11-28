import re,sys
F="/home/claude/local.jl/benchmarks/stade_vs_jax/work/full3/C/unet2.cuda.f1.jl"
lines=open(F).read().split("\n")[47713:48027]   # unet2_cuda
def strip_mt(s):
    while True:
        i=s.find("CUDA.maxthreads(")
        if i<0: return s
        j=i+len("CUDA.maxthreads("); d=1
        while d>0:
            d+= (s[j]=="(") - (s[j]==")"); j+=1
        s=s[:i]+"1024"+s[j:]
def tr(c):
    c=strip_mt(c)
    c=c.replace("&&"," and ").replace("||"," or ").replace("Base.cld","CLD")
    c=re.sub(r"\bdiv\(","DIV(",c); c=re.sub(r"\bmod\(","MOD(",c)
    c=c.replace("!="," != ")
    return c
CLD=lambda a,b:-(-a//b)
DIV=lambda a,b:int(a/b) if (a<0)!=(b<0) and a%b else a//b
MOD=lambda a,b:a%b
sizes={"c16_n256":(64,3,16),"c32_n128":(32,3,32),"c64_n64":(16,3,64),"c128_n32":(8,3,128)}
# collect (kernel, cond) pairs in text order
pairs=[]
for ln,l in enumerate(lines):
    m=re.match(r"\s*(?:el)?if (.*)$",l)
    if m and ln+1<len(lines):
        nxt=lines[ln+1]
        k=re.search(r"cuda_kernel_unet2_([0-9a-z_]+)!",nxt)
        if k and "@cuda" in nxt and "nthread_per_block" not in nxt.split("cuda_kernel")[0]:
            pairs.append((k.group(1),m.group(1)))
    # plain kernels (no condition): kernel launched with nthread_per_block
conv_ids=sorted({re.match(r"(\d+)",k).group(1) for k,_ in pairs},key=int)
for lab,(q,c0,c) in sizes.items():
    env=dict(q=q,c0=c0,c=c,n=4*q,n2=2*q,n4=q,c2=2*c,c4=4*c,co=3,nthread_per_block=256,CLD=CLD,DIV=DIV,MOD=MOD)
    out=[]
    for cid in conv_ids:
        chosen="plain"
        for k,cond in pairs:
            if not k.startswith(cid+"_"): continue
            try:
                ok=eval(tr(cond).rstrip(),{},env)
            except Exception as e:
                chosen="ERR:"+str(e)[:30]; break
            if ok: chosen=k; break
        out.append(f"{cid}:{chosen.split('_',1)[1] if '_' in chosen else chosen}")
    print(lab," ".join(out))
print("conv ids",conv_ids)

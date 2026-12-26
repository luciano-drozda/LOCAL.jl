"""v0.11.0 against v0.10.38 and November. Usage: analyze.py RUN1_job2142051.json RUN2_job2142100.json"""
import json, math, sys
import os
K=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..',''); R=K+'remeasure_2026-12-25/'
def runs(p):
    d=json.load(open(p)); return d.get('result',d)['runs']
def stade(paths):
    out={}
    for p in paths:
        for r in runs(p):
            q=r.get('result')
            if r['fw']!='stade' or r['status'] or r['exit']!=0 or not q: continue
            for y in q['results']:
                out[(r['kernel'],y['size'],r['config'],r['phase'])]=dict(y,_mem=(r.get('gpu') or {}).get('mem_used_max_mib'),_thr=(r.get('gpu') or {}).get('throttle_bad'))
    return out
new=stade(sys.argv[1:]); old=stade([R+'TIME1_job2141563.json',R+'TIME2_job2141621.json',R+'MEM_job2141624.json']); nov=stade([K+'full_2026-11-28/FULLT4_time.json',K+'memory_2026-11-29/MEMV3_result.json'])
gm=lambda v: math.exp(sum(map(math.log,v))/len(v))
print('errors:',[(k,y['error'][:80]) for k,y in new.items() if 'error' in y], ' bad throttle:',[k for k,y in new.items() if y['_thr']])
g1=[(y[n],k,n) for k,y in new.items() for n in ('primal_relerr','grad_relerr') if y.get(n) is not None]
print('G1 values',len(g1),'max',max(g1))
ec=[(k,y['elements_changed']) for k,y in new.items() if k[3]=='time' and y.get('elements_changed') is not None]
print('elements changed: cases',len(ec),'zero:',[k for k,v in ec if v==0])
dd=[y['dead_args_grad_maxdiff'] for y in new.values() if 'dead_args_grad_maxdiff' in y]; print('dead-array grad diff',len(dd),max(dd,default=None))
def chk(a,b):
    return max(abs(float(a[n])-float(b[n]))/max(abs(float(b[n])),1e-300) for n in ('grad_sum_str','grad_abs_str','grad_sq_str'))
for lab,ref in [('new C/A vs old code, this morning',lambda k:old.get(k)),('new vs old script in the same job (C0/A0)',lambda k:new.get((k[0],k[1],k[2]+'0',k[3]))),('one block (B1) vs default cap (C)',None)]:
    v=[]
    for k,y in new.items():
        if k[3]!='time' or 'grad_sum_str' not in y: continue
        if ref is None: z=new.get((k[0],k[1],'C','time')) if k[2]=='B1' else None
        else: z=ref(k) if k[2] in ('C','A') else None
        if z and 'grad_sum_str' in z: v.append((chk(y,z),k[0],k[1],k[2]))
    print(f'checksums {lab}: {len(v)} cases, max rel diff {max(v) if v else None}; kernels {sorted({x[1] for x in v})}')
print('\n== time: median, ms. ratios new/this morning, new/Nov; old-script twin C0/A0 where present')
for key in ('primal_wall','adjoint_wall'):
    rows=[];
    for k,y in sorted(new.items()):
        if k[3]!='time' or k[1]=='tiny' or k[2] not in ('C','A') or key not in y: continue
        a=y[key]['median']*1e3
        ref=new.get((k[0],k[1],k[2]+'0','time')) or old.get(k)
        if not ref: continue
        b=ref[key]['median']*1e3; n=nov.get(k); rows.append((a/b,k[0],k[1],k[2],b,a, a/(n[key]['median']*1e3) if n and key in n else None))
    print(f'-- {key}: {len(rows)} cases, new/old geomean {gm([r[0] for r in rows]):.3f}, range {min(r[0] for r in rows):.3f} .. {max(r[0] for r in rows):.3f}')
    for ker in sorted({r[1] for r in rows}):
        s=[r for r in rows if r[1]==ker]; nn=[r[6] for r in s if r[6]]
        print(f'     {ker:18} new/old {gm([r[0] for r in s]):.3f} ({min(r[0] for r in s):.3f}..{max(r[0] for r in s):.3f}) new/Nov {gm(nn) if nn else float("nan"):.3f}')
    for r in rows:
        if r[1] in ('unet2','conv3x3') : print(f'        {r[1]:8} {r[2]:16} {r[3]}  {r[4]:8.3f} -> {r[5]:8.3f} ms')
print('\n== memory, MB: Nov | this morning | new')
for k,y in sorted(new.items()):
    if not k[3].startswith('mem') or k[1]=='tiny': continue
    key='peak_exact_primal_mb' if k[3]=='mem_primal' else 'peak_exact_adjoint_mb'
    o=old.get(k); n=nov.get(k)
    live=' '.join(f'{a}={y[a]}' for a in y if 'live' in a)
    print(f'   {k[0]:18} {k[1]:16} {k[2]:3} {k[3]:12} {(n or {}).get(key)} | {(o or {}).get(key)} | {y.get(key)}  {live}')

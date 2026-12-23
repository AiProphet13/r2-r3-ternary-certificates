"""Exact six-square threshold within the 351-chart, 18-form absorption family.
The global R(3)<=7 result is separate. Noncoverage here cannot prove R(3)>=7.
"""
import json,time,argparse
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb

def cutoff(lut,f,all_forms=False):
    n=len(f);best=np.full(n,99,dtype=np.uint8)
    maps=np.tile(np.arange(27,dtype=np.int16),(n,1))
    forms=np.full(n,-1,dtype=np.int8)
    jbase=qb.FORM_KEYS.index((1,0,1))
    for chart in r.CHARTS:
        live=np.flatnonzero(best>6)
        if not len(live):break
        t=(f[live][:,chart].reshape(-1,9,3)@r.IVZ)%3;A,B,C=t.transpose(2,0,1)
        for h in r.SHIFT2:
            sub=np.flatnonzero(best[live]>6)
            if not len(sub):break
            idx=live[sub];bb=B[sub];cc=C[sub]
            a=(A[sub]+h*bb+h*h*cc)%3;b=(bb-h*cc)%3
            if all_forms:v,which=qb.choose(lut,a,b,cc)
            else:
                v=lut[qb.qpt((a+b*b+cc*cc)%3),qb.qpt(b),qb.qpt(cc)]+3
                which=np.full(len(v),jbase,dtype=np.int8)
            ok=v<best[idx];ii=idx[ok]
            best[ii]=v[ok];forms[ii]=which[ok]
            local=(np.arange(9)[:,None]*3+(np.arange(3)[None,:]+h[:,None])%3).reshape(-1)
            maps[ii]=chart[local]
    return best,maps,forms

def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=100000);p.add_argument('--out',default='six_threshold.json');a=p.parse_args();st=time.perf_counter()
    layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    rng=np.random.default_rng(20261219);rng.integers(0,3,(59049,27),dtype=np.int16)
    f=r.truth(rng.integers(0,3,(a.count,27),dtype=np.int16))
    first,maps,forms=cutoff(lut,f);print('fixed coupling threshold',r.hist(first),flush=True)
    live=np.flatnonzero(first>6)
    best,m2,j2=cutoff(lut,f[live],all_forms=True)
    first[live]=best;maps[live]=m2;forms[live]=j2
    qb.verify(lut,f,first,maps,forms,cost,witness,reachable)
    rem=np.flatnonzero(first>6)
    data=dict(result='PASS',sample_count=len(f),counts_first_witness_or_exhaustive_failure=r.hist(first),six_or_less=int(len(f)-len(rem)),seven_in_family=int(len(rem)),advanced_search_count=len(live),residual_examples=[dict(index=int(i),coefficients=r.coeff(f[i:i+1])[0].tolist(),truth_table=f[i].tolist()) for i in rem[:100]],seconds=round(time.perf_counter()-st,3))
    r.ck(np.all(first<=7),'seven theorem consistency')
    open(a.out,'w').write(json.dumps(data,indent=2));print(json.dumps({k:v for k,v in data.items() if k!='residual_examples'},indent=2),flush=True)
if __name__=='__main__':main()

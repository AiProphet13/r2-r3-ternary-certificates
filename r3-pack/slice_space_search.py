"""Exhaust simultaneous bivariate affine-plus-square subspace generation.
Quotient by affine functions is GF(3)^6. One new square adds one dimension.
This computes the exact minimum for jointly computing a specified triple of
bivariate functions before the absorption coupling. No unrestricted R(3)
lower bound follows from a residual in this restricted decomposition.
"""
import argparse,itertools,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import prime_atta_r3 as r

QDIM=6
POW=3**np.arange(5,-1,-1,dtype=np.int16)
V=np.array(list(itertools.product(range(3),repeat=6)),dtype=np.int16)
PN=[i for i,v in enumerate(V) if any(v) and next(a for a in v if a)==1]
PN=np.array(PN,dtype=np.int16)
NEG=(((-V[PN])%3)@POW).astype(np.int16)
PI=np.zeros(len(V),dtype=np.int16)
PI[PN]=np.arange(1,len(PN)+1,dtype=np.int16);PI[NEG]=PI[PN]
BITS=[0]+[1<<i for i in range(364)]
FULL=(1<<364)-1
ADDS=(((V[:,None,:]+V[None,:,:])%3)@POW).astype(np.int16)
QIDX=np.flatnonzero(r.EX2.sum(axis=1)>=2)
AIDX=np.flatnonzero(r.EX2.sum(axis=1)<2)
QCO=np.zeros((729,9),dtype=np.int16);QCO[:,QIDX]=V
AFF=np.zeros((27,9),dtype=np.int16);AFF[:,AIDX]=np.array(list(itertools.product(range(3),repeat=3)))
QT=QCO@r.V2%3;AT=AFF@r.V2%3
SQ=((QT[:,None,:]+AT[None,:,:])%3)**2%3
SQCO=(SQ@r.IV2)%3
SQRAW=SQCO[:,:,QIDX]@POW
SQPROJ=PI[SQRAW]
NEXT=[]
for row in [SQPROJ[0]]+[SQPROJ[n] for n in PN]:
    NEXT.append(sum(BITS[i] for i in set(map(int,row))))
def points(mask):
    while mask:
        b=mask&-mask;yield b.bit_length();mask^=b
def vectors(mask):
    ps=np.array(list(points(mask)),dtype=np.int16)-1
    return np.concatenate([np.array([0],dtype=np.int16),PN[ps],NEG[ps]])
def sq_candidates(mask):
    cand=NEXT[0]
    for p in points(mask):cand|=NEXT[p]
    return cand&~mask
def child(mask,p,vec):
    q=PN[p-1]
    ids=PI[ADDS[q,vec]]
    return mask|sum(BITS[int(i)] for i in ids)
def extensions(mask):
    vec=vectors(mask)
    rem=FULL^mask
    while rem:
        p=(rem&-rem).bit_length();s=child(mask,p,vec)
        yield s;rem&=~s

def bfs():
    layers=[{0}];reachable=[{0:None}];adj={}
    for d in range(6):
        children=set();reach={}
        for mask in layers[d]:
            cand=sq_candidates(mask) if mask in reachable[d] else 0
            ext=list(extensions(mask));adj[mask]=ext
            children.update(ext)
            for s in ext:
                if s&cand and s not in reach:
                    # Any available new direction in this extension yields
                    # the same child; remember it for concrete gate witness.
                    want=(s&cand&-(s&cand)).bit_length()
                    reach[s]=(mask,want)
        layers.append(children);reachable.append(reach)
        print('dimension',d+1,'all',len(children),'reachable',len(reach),flush=True)
    r.ck([len(s) for s in layers]==[1,364,11011,33880,11011,364,1],'Gaussian census')
    r.ck(FULL in reachable[6],'full span reachable')
    # containment DP, retaining a minimal reachable super-space witness
    cost={FULL:6};witness={FULL:FULL}
    for d in range(5,-1,-1):
        for mask in layers[d]:
            if mask in reachable[d]:cost[mask]=d;witness[mask]=mask
            else:
                s=min(adj[mask],key=lambda x:(cost[x],x))
                cost[mask]=cost[s];witness[mask]=witness[s]
    return layers,reachable,cost,witness
def table(layers,cost):
    size=365
    lut=np.zeros((size,size,size),dtype=np.uint8)
    # All triples span at most three. Later lower-rank writes overwrite.
    for d in range(3,-1,-1):
        for mask in layers[d]:
            ps=[0,*points(mask)]
            lut[np.ix_(ps,ps,ps)]=cost[mask]
    r.ck(np.all(lut<=6),'lookup bounds')
    return lut
def quotpoints(t):
    c=(np.asarray(t,dtype=np.int16)@r.IV2)%3
    return PI[c[...,QIDX]@POW]
def submask_for(vs):
    ids=np.array([0],dtype=np.int16)
    for v in vs:
        if v==0:continue
        ids=np.unique(np.concatenate([ids,ADDS[v,ids],ADDS[(-V[v]%3)@POW,ids]]))
    return sum(BITS[int(p)] for p in set(PI[ids].tolist()))
def witness_squares(mask,reachable):
    if mask==0:return []
    d=round(np.log(2*mask.bit_count()+1)/np.log(3))
    prev,p=reachable[d][mask]
    pre=witness_squares(prev,reachable)
    # Find square input in affine span + previous quotient space.
    for q in vectors(prev):
        a=np.flatnonzero(SQPROJ[q]==p)
        if len(a):
            inner=(QT[q]+AT[a[0]])%3;out=inner*inner%3
            pre.append((inner,out));return pre
    raise AssertionError('missing square witness')
def solve(A,b):
    # A: basis rows, b truth row. Solve x A=b by row reductions on A^T.
    M=np.column_stack([A.T,b]).astype(np.int16)%3;n,m=M.shape;cols=m-1
    rr=0;piv=[]
    for j in range(cols):
        v=np.flatnonzero(M[rr:,j])
        if not len(v):continue
        i=rr+int(v[0]);M[[rr,i]]=M[[i,rr]];M[rr]=M[rr]*M[rr,j]%3
        for k in range(n):
            if k!=rr:M[k]=(M[k]-M[k,j]*M[rr])%3
        piv.append(j);rr+=1
        if rr==n:break
    r.ck(not np.any(M[rr:,-1]),'inconsistent slice')
    x=np.zeros(cols,dtype=np.int16);x[piv]=M[:rr,-1]
    r.ck(np.array_equal(x@A%3,b),'solve')
    return x

def compile_three(a,b,c,cost,witness,reachable):
    t=np.array([a,b,c],dtype=np.int16)
    q=((t@r.IV2)%3)[:,QIDX]@POW
    U=submask_for(q);S=witness[U]
    gs=witness_squares(S,reachable)
    B=r.LIN2.copy();program=[]
    for inner,out in gs:
        w=solve(B,inner);program.append(w.tolist());B=np.vstack([B,out])
    readout=[solve(B,v).tolist() for v in t]
    r.ck(len(gs)==cost[U],'compiler cost')
    return program,readout
def all_chart(lut,f):
    n=len(f);best=np.full(n,99,dtype=np.uint8);maps=np.tile(np.arange(27,dtype=np.int16),(n,1))
    # Need at least dimension target. Use no speculative early stop since
    # several easy charts may have cost <5; 3 is minimum raw two-coupling cost.
    for chart in r.CHARTS:
        live=np.flatnonzero(best>3)
        if not len(live):break
        t=(f[live][:,chart].reshape(-1,9,3)@r.IVZ)%3;A,B,C=t.transpose(2,0,1)
        cpt=quotpoints(C)
        for h in r.SHIFT2:
            sub=np.flatnonzero(best[live]>3)
            if not len(sub):break
            ix=live[sub];c=C[sub];b0=B[sub];a0=A[sub]
            b=(b0-h*c)%3;a=(a0+h*b0+h*h*c+b*b+c*c)%3
            v=lut[quotpoints(a),quotpoints(b),cpt[sub]]+3
            ok=v<best[ix];ind=ix[ok];best[ind]=v[ok]
            local=(np.arange(9)[:,None]*3+(np.arange(3)[None,:]+h[:,None])%3).reshape(-1)
            maps[ind]=chart[local]
    norm=np.take_along_axis(f,maps,axis=1);a,b,c=r.slices(norm)
    r.ck(np.array_equal(lut[quotpoints(a),quotpoints(b),quotpoints(c)]+3,best),'chart table')
    # Verify the actual reconstructed truth table with the coupling formula.
    z=np.arange(3,dtype=np.int16)
    rec=((a[:,:,None]-z*z-(z+b[:,:,None])**2-(z*z+c[:,:,None])**2)%3).reshape(-1,27)
    out=np.empty_like(rec);np.put_along_axis(out,maps,rec,axis=1)
    r.ck(np.array_equal(out,f),'truth recovery')
    return best,maps

def exact_fixed(layers,cost):
    # Number of ordered triples in GF(3)^d that span all d dimensions:
    # d=0:1; d=1:(27-1); d=2:(27-1)(27-3); d=3:...*(27-9).
    # Each quotient has 27 affine representatives, independently.
    h=Counter()
    for d in range(4):
        weight=27**3
        for i in range(d):weight*=27-3**i
        for s in layers[d]:h[cost[s]+3]+=weight
    r.ck(sum(h.values())==r.N,'complete triple census')
    return dict(counts=dict(sorted(h.items())),fractions={k:v/r.N for k,v in sorted(h.items())})
def verify_subspace_program(program,readout):
    B=r.LIN2.copy()
    for w in program:
        inner=np.asarray(w)@B%3;B=np.vstack([B,inner*inner%3])
    return np.asarray(readout)@B%3
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='r3_shared_results');p.add_argument('--search',type=int,default=100000);p.add_argument('--seed',type=int,default=20261219);p.add_argument('--hard',default='r3_results/audit_r3.json')
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);start=time.perf_counter()
    layers,reachable,cost,witness=bfs()
    print('census exact fixed',exact_fixed(layers,cost),flush=True)
    # Independently replay every reachable subspace witness, using actual
    # square outputs and affine input vectors rather than only masks.
    checked=0
    for d,states in enumerate(reachable):
        for S in states:
            gs=witness_squares(S,reachable)
            B=r.LIN2.copy()
            for inner,v in gs:
                w=solve(B,inner)
                r.ck(np.array_equal((w@B%3)**2%3,v),'square witness')
                B=np.vstack((B,v))
            q=((B@r.IV2)%3)[:,QIDX]@POW
            r.ck(submask_for(q)==S,'wrong space')
            checked+=1
    print('witness spaces',checked,flush=True)
    lut=table(layers,cost)
    results=dict(result='PASS',all_subspaces=[len(s) for s in layers],reachable_subspaces=[len(s) for s in reachable],
                 verified_subspace_witnesses=checked,exact_fixed_chart=exact_fixed(layers,cost),
                 dimension_minimum_histograms={str(d):dict(Counter(cost[s] for s in layers[d])) for d in range(4)})
    (out/'subspace_census.json').write_text(json.dumps(results,indent=2))
    if a.search:
        # Reproduce the exact uniform random sample from prime_atta_r3.
        rng=np.random.default_rng(a.seed);rng.integers(0,3,(59049,27),dtype=np.int16)
        f=r.truth(rng.integers(0,3,(a.search,27),dtype=np.int16))
        best,maps=all_chart(lut,f);results['uniform_sample']={'count':len(f),'counts':r.hist(best)}
        print('shared orbit search',r.hist(best),flush=True)
        hard=np.flatnonzero(best>=7)
        examples=[]
        for i in hard[:1000]:
            norm=f[i,maps[i]][None,:];aa,bb,cc=r.slices(norm)
            prog,read=compile_three(aa[0],bb[0],cc[0],cost,witness,reachable)
            v=verify_subspace_program(prog,read);r.ck(np.array_equal(v,np.array([aa[0],bb[0],cc[0]])),'compiled control')
            examples.append(dict(index=int(i),count=int(best[i]),coefficients=r.coeff(f[i:i+1])[0].tolist(),
                  new_to_old=maps[i].tolist(),square_inputs=prog,slice_readouts=read))
        results['residual_examples']=examples
    if Path(a.hard).exists():
        hard=json.loads(Path(a.hard).read_text())['affine_search']['residual_examples']
        ff=np.array([e['truth_table'] for e in hard if e['count']==8],dtype=np.int16)
        if len(ff):
            best,maps=all_chart(lut,ff);results['previous_8_examples']={'count':len(ff),'counts':r.hist(best)}
            print('previous 8 examples',r.hist(best),flush=True)
    results['seconds']=round(time.perf_counter()-start,3)
    (out/'audit_shared.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()

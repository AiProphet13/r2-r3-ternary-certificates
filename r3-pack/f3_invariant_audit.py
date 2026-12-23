"""Full atlas diagnostic for affine-invariant lower bounds and coordinate-specific
slice rank; independent direct mixed-annihilator validation on a sample."""
import itertools,json,time
from collections import Counter,defaultdict
import numpy as np
import f3_complexity_probe as p

def rank1_batch(A):
    A=np.asarray(A,np.int16)%3;N,m,n=A.shape
    ix=np.argmax(A.reshape(N,-1)!=0,axis=1);i,j=ix//n,ix%n;row=np.arange(N);v=A[row,i,j]
    outer=A[row,:,j][:,:,None]*A[row,i,:][:,None,:]
    return np.all((A*v[:,None,None]-outer)%3==0,axis=(1,2))
def flatten_le2(A):
    return np.any(np.all((p.PRJ[3][None,:,:]@A)%3==0,axis=2),axis=1)
def batch_slice_rank(f):
    N=len(f);T=f.reshape(N,3,3,3);sr=np.full(N,3,np.uint8)
    for m in range(3):
        A=np.moveaxis(T,m+1,1).reshape(N,3,9)
        sr[flatten_le2(A)]=2
    for m in range(3):
        A=np.moveaxis(T,m+1,1).reshape(N,3,9)
        sr[rank1_batch(A)]=1
    sr[~np.any(f,axis=1)]=0
    for i,j in itertools.combinations(range(3),2):
        ids=np.flatnonzero(sr==3)
        if len(ids)==0:break
        U=T[ids].transpose(0,i+1,j+1,3-i-j+1)
        for K in p.KERNEL:
            M=np.einsum('ai,nijk->najk',K,U,optimize=True)%3
            ok=rank1_batch(M.transpose(0,2,1,3).reshape(len(ids),3,6))
            sr[ids[ok]]=2
            # Drop successes to save more work.
            keep=~ok;ids=ids[keep];U=U[keep]
            if len(ids)==0:break
    return sr

def independent_sr(f):
    T=np.asarray(f,np.int16).reshape(3,3,3)%3
    ranks=p.axis_matrix_ranks(f)
    if min(ranks)<=2:return min(ranks)
    for i,j in itertools.combinations(range(3),2):
        U=T.transpose(i,j,3-i-j)
        for a in p.KERNEL:
            for b in p.KERNEL:
                if not np.any(np.einsum('ai,bj,ijk->abk',a,b,U)%3):return 2
    return 3

def main():
    start=time.perf_counter();C=p.ATLAS.astype(np.int16);K=np.load('r3_five_witnesses.npz')['cost'];W=p.WEIGHTS.astype(np.int64)*81
    D=np.max(np.where(C!=0,p.r.DEG,0),axis=1);N=len(C);E=np.empty(N,np.uint8);S=E.copy();L=E.copy();LS=np.empty(N,bool)
    for off in range(0,N,2048):
        c=C[off:off+2048];f=c@p.V%3;ix=slice(off,off+len(c))
        delta=(f[:,p.SHIFT]-f[:,None,:])%3;rad=np.all(delta==delta[:,:,:1],axis=2).sum(1)
        assert np.all(np.isin(rad,[1,3,9,27]));e=3-np.searchsorted([1,3,9,27],rad);E[ix]=e
        dd=(f[:,p.DIR_SHIFT2]-2*f[:,p.DIR_SHIFT]+f[:,None,:])%3;ls=(np.all(dd==dd[:,:,:1],axis=2)&(dd[:,:,0]!=0)).any(1);LS[ix]=ls
        L[ix]=np.maximum(np.maximum(D[ix]-1,e),e+((e>0)&~ls))
        S[ix]=batch_slice_rank(f)
    assert np.all(L<=K)
    # Invariant quotient dimension has exact lower and known smaller-input upper.
    assert np.all(K<=np.array([0,1,3,6])[E])
    rng=np.random.default_rng(20261219);ids=rng.choice(N,256,replace=False)
    for j in ids:
        f=C[j]@p.V%3;assert int(S[j])==independent_sr(f)==p.exact_slice_rank_3x3x3(f)
    # Independent cross-mode validation on actual rank-2 mixed slices with all flattenings 3.
    checks=0
    for _ in range(256):
        a,b=rng.integers(0,3,(2,3));M,N0=rng.integers(0,3,(2,3,3));f=(a[:,None,None]*M[None,:,:]+b[None,:,None]*N0[:,None,:]).reshape(27)%3
        assert independent_sr(f)==p.exact_slice_rank_3x3x3(f)==int(batch_slice_rank(f[None,:])[0])<=2
        if min(p.axis_matrix_ranks(f))==3:checks+=1
    basic=np.maximum(np.maximum(D-1,0),E);degree=np.maximum(D-1,0)
    def stat(mask):return {'orbits':int(mask.sum()),'functions':int(W[mask].sum())}
    # Slice rank is not AGL/affine-output invariant. Only counts of canonical representative tensors.
    cross=defaultdict(int)
    for d,s,k in zip(D,S,K):cross[f'{d},{s},{k}']+=1
    gaps=defaultdict(list)
    for i,(d,s,k) in enumerate(zip(D,S,K)):
        key=(int(d),int(s));a=gaps[key]
        if not a:a.extend([int(k),int(k),i,i])
        if k<a[0]:a[0]=int(k);a[2]=i
        if k>a[1]:a[1]=int(k);a[3]=i
    extremes=[dict(degree=d,slice_rank=s,min_R=v[0],max_R=v[1],min_id=v[2],max_id=v[3]) for (d,s),v in sorted(gaps.items())]
    result=dict(result='PASS',orbit_count=len(C),weighted_functions=int(W.sum()),lower_bound_violations=int(np.sum(L>K)),degree_bound_tight=stat(K==degree),dimension_degree_bound_tight=stat(K==basic),enhanced_bound_tight=stat(K==L),last_square_obstruction_improvements=stat(L>basic),dimension_hist={str(i):stat(E==i) for i in range(4)},representative_slice_rank_hist={str(i):int((S==i).sum()) for i in range(4)},representative_degree_slice_cost_hist=dict(cross),degree_slice_extremes=extremes,independent_slice_rank_checks=len(ids)+256,mixed_rank2_full_flattening_examples=checks,seconds=round(time.perf_counter()-start,3))
    np.savez_compressed('f3_invariant_atlas.npz',degree=D,nonlinear_dimension=E,constant_nonzero_second_difference=LS,structural_lower=L,representative_slice_rank=S,exact_cost=K)
    open('f3_invariant_audit.json','w').write(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ['representative_degree_slice_cost_hist','degree_slice_extremes']},flush=True)
    print('same degree/slice rank extremes',extremes,flush=True)
if __name__=='__main__':main()

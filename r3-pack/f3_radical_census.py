"""Independent exact count of nonlinear-dimension classes via subspace inversion."""
import json,itertools
import numpy as np
import f3_complexity_probe as p
def gaussian(n,k):
    if k<0 or k>n:return 0
    a=b=1
    for i in range(k):
        a*=3**(n-i)-1;b*=3**(k-i)-1
    assert a%b==0
    return a//b
def main():
    a=[];counts={}
    for n in range(7):
        total=3**(3**n-n-1)
        v=total-sum(gaussian(n,s)*a[s] for s in range(n));a.append(v)
        counts[str(n)]=[3**(n+1)*gaussian(n,s)*a[s] for s in range(n+1)]
        assert sum(counts[str(n)])==3**(3**n)
    old=json.load(open('f3_invariant_audit.json'))['dimension_hist']
    assert counts['3']==[old[str(s)]['functions'] for s in range(4)]
    # All unshifted quadratic polynomials modulo affine output, n=3.
    inds=np.flatnonzero(p.r.DEG==2);tu=np.array(list(itertools.product(range(3),repeat=6)),np.int16);C=np.zeros((729,27),np.int16);C[:,inds]=tu
    mats=np.zeros((729,3,3),np.int16)
    for j,e in enumerate(p.r.EX3[inds]):
        i,k=np.where(e)[0][[0,-1]]
        if i==k:mats[:,i,i]=tu[:,j]
        else:mats[:,i,k]=mats[:,k,i]=2*tu[:,j]%3
    ranks=np.array([p.rank(M) for M in mats]);A=p.CertifiedAtlas()
    ids=A.lut.lookup(C[:,p.Q].astype(np.uint8));assert np.array_equal(A.cost[ids],ranks)
    out=dict(result='PASS',essential_quotient_count=[str(v) for v in a],weighted_n3=counts['3'],weighted_by_n={n:[str(v) for v in cs] for n,cs in counts.items()},quadratic_quotient_functions=729,quadratic_rank_exact_cost_hist={str(i):int((ranks==i).sum()) for i in range(4)})
    open('f3_radical_census.json','w').write(json.dumps(out,indent=2))
    print('n3',counts['3'],'quadratic histogram',out['quadratic_rank_exact_cost_hist'],flush=True)
if __name__=='__main__':main()

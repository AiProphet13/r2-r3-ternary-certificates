"""Exact CP rank tests by rank-one matrix extension spaces, to rank <=6.
If no <=6 decomposition exists, retained lower/upper interval is honest.
"""
import itertools,json,time
from collections import Counter
import numpy as np
import f3_complexity_probe as p
RANK1=np.array([np.outer(a,b).ravel() for a in p.PRJ[3] for b in p.PRJ[3]],np.int16)
assert len(RANK1)==169
PW=3**np.arange(8,-1,-1,dtype=np.int32)
def normalize(x):
    return x*int(x[np.argmax(x!=0)])%3 if x.any() else x
def key(x):return int(normalize(x)@PW)
def exact_up_to6(f):
    axes=p.axis_matrix_ranks(f);lo,hi=p.cp_rank_bounds(f,axes)
    if lo==hi:return lo,hi,0
    m=int(np.argmax(axes));q=axes[m];W,pi=p.rref(np.moveaxis(f.reshape(3,3,3),m,0).reshape(3,9));W=W.astype(np.int16)
    R=p.reduce(RANK1,W,pi)%3
    R=R*np.take_along_axis(R,np.argmax(R!=0,axis=1)[:,None],axis=1)%3
    keys=R@PW;groups={int(k):RANK1[keys==k] for k in np.unique(keys)};base=groups.pop(0,np.empty((0,9),np.int16))
    dirs={int(k):R[np.flatnonzero(keys==k)[0]] for k in groups};N=0
    # Every minimal containing rank-one generated space has dimension its CP rank.
    # Modulo W a rank d space has dimension d-q. Its projected generators span it.
    def test(keys,d):
        nonlocal N
        pieces=[base]+[groups[k] for k in keys if k in groups]
        if sum(len(a) for a in pieces)<d:return False
        N+=1
        # Since the extension has dimension d, spanning d dimensions implies W is contained.
        return p.rank(np.vstack(pieces))==d
    for d in range(lo,min(hi-1,6)+1):
        r=d-q
        if r==1:
            for k in dirs:
                if test([k],d):return d,d,N
        elif r==2:
            seen=set()
            for a,b in itertools.combinations(dirs,2):
                v,w=dirs[a],dirs[b]
                ks=tuple(sorted((a,b,key((v+w)%3),key((v-w)%3))))
                if ks in seen:continue
                seen.add(ks)
                if test(ks,d):return d,d,N
        elif r==3 and q==3:
            seen=set()
            for a,b,c in itertools.combinations(dirs,3):
                B=np.stack([dirs[a],dirs[b],dirs[c]])
                V=p.PRJ[3]@B%3
                if not np.all(V.any(axis=1)):continue
                V=V*np.take_along_axis(V,np.argmax(V!=0,axis=1)[:,None],axis=1)%3
                ks=tuple(sorted((V@PW).tolist()))
                if ks in seen:continue
                seen.add(ks)
                if test(ks,d):return d,d,N
        else:
            # No claim for unenumerated higher-dimensional quotients.
            return d,hi,N
    return min(hi,max(lo,min(hi-1,6)+1)),hi,N

def main():
    t=time.perf_counter();rows=json.load(open('f3_probe_witnesses.json'));out=[];tests=0
    for j,a in enumerate(rows):
        f=np.asarray(a['truth'],np.int16);lo,hi,n=exact_up_to6(f);tests+=n
        old=p.cp_rank_bounds(f)
        assert old[0]<=lo<=hi<=old[1]
        out.append(dict(name=a['name'],exact_R=a['R'],cp_lower=lo,cp_upper=hi,checked_rank_one_extension_spaces=n))
        if j%40==39:print('CP probes',j+1,'exact',sum(a['cp_lower']==a['cp_upper'] for a in out),flush=True)
    J=dict(result='PASS',functions=len(rows),exact=sum(a['cp_lower']==a['cp_upper'] for a in out),intervals=dict(Counter(f"{a['cp_lower']}-{a['cp_upper']}" for a in out)),extension_tests=tests,seconds=round(time.perf_counter()-t,3),rows=out)
    open('f3_cp_rank_audit.json','w').write(json.dumps(J,indent=2));print({k:v for k,v in J.items() if k!='rows'},flush=True)
if __name__=='__main__':main()

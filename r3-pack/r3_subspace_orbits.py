"""Merge the safe flag-representative cover into exact global AGL
subspace orbits. A subspace is characterized up to AGL by canonicalizing
all its points in a chosen anchor function orbit and taking the minimum
RREF under that anchor's projective stabilizer.
"""
import pickle,time,json
from collections import defaultdict
import numpy as np
from r3_five_tree import Q,VT,IQ,proj,normalize,code,rref
from r3_function_lookup import Lookup,C,W,P
G=len(P)
def batched_rref(B):
    B=B.copy().astype(np.int16);n,k,w=B.shape
    cur=np.zeros(n,np.int16);at=np.arange(n)
    for j in range(w):
        active=cur<k;valid=active[:,None]&(np.arange(k)[None,:]>=cur[:,None])&(B[:,:,j]!=0)
        yes=valid.any(1)
        if not yes.any():continue
        ix=at[yes];p=valid[yes].argmax(1);rr=cur[yes]
        tmp=B[ix,rr].copy();B[ix,rr]=B[ix,p];B[ix,p]=tmp
        v=B[ix,rr].copy();v=v*v[:,j,None]%3
        B[ix]=(B[ix]-B[ix,:,j,None]*v[:,None,:])%3
        B[ix,rr]=v;cur[yes]+=1
        if np.all(cur==k):break
    assert np.all(cur==k)
    return B
def main():
    st=time.perf_counter();lut=Lookup()
    with open('r3_five_tree.pkl','rb') as f:T=pickle.load(f)
    results=[];stabcache={}
    def stabilizer(oid):
        if oid not in stabcache:
            q=normalize(C[oid,Q][None,:])[0].astype(np.uint8)
            # For quotient functions, projective AGL stabilizer has the
            # same size as stabilizer in AGL x sign, for nonzero functions.
            expect=2*G//int(W[oid])
            if expect==1:stabcache[oid]=np.array([np.flatnonzero(np.all(P==np.arange(27),axis=1))[0]])
            else:
                t=q@VT%3;gg=[]
                for off in range(0,G,16384):
                    im=t[P[off:off+16384]]@IQ%3
                    keep=np.all(im==q,axis=1)|np.all(im==2*q%3,axis=1)
                    gg.extend((off+np.flatnonzero(keep)).tolist())
                stabcache[oid]=np.array(gg,dtype=np.int32)
            assert len(stabcache[oid])==expect
        return stabcache[oid]
    for k,level in enumerate(T,1):
        unique={B.tobytes():B for B,piv,S,path in level};sig=defaultdict(list)
        for B in unique.values():
            pts=proj(k)@B%3;ids=lut.lookup(pts);sig[tuple(sorted(ids.tolist()))].append((B,pts,ids))
        ncoll=sum(len(v) for v in sig.values() if len(v)>1)
        print('dimension',k,'signature classes',len(sig),'collision subspaces',ncoll,flush=True)
        count=0;clusters=[]
        for key,members in sig.items():
            if len(members)==1:count+=1;continue
            # Choose invariant anchor orbit with smallest stabilizer.
            uniqueids=sorted(set(key));anchor=max(uniqueids,key=lambda j:(W[j],-key.count(j),-j))
            S=stabilizer(anchor);keys=[]
            for B,pts,ids in members:
                ix=np.flatnonzero(ids==anchor);oid,h,g3,g2=lut.lookup(pts[ix],True);assert np.all(oid==anchor)
                p=np.take_along_axis(P[g2//2],np.take_along_axis(P[g3//2],P[h//2],axis=1),axis=1)
                # Transport each anchor to the canonical projective point.
                inv=np.argsort(p,axis=1);mins=[]
                for tr in inv:
                    bv=(B@VT%3)[:,tr]
                    b=(bv[:,P[S]].transpose(1,0,2)@IQ)%3
                    b=batched_rref(b);codes=code(b)
                    # Lex min of rows' base-three codes.
                    ix0=np.lexsort(codes.T[::-1])[0];mins.append(tuple(int(x) for x in codes[ix0]))
                keys.append(min(mins))
            a=len(set(keys));count+=a;clusters.append(dict(size=len(members),merged_orbits=a,anchor=int(anchor),anchor_stabilizer=len(S)))
        results.append(dict(dimension=k,flag_representatives=len(level),distinct_RREF=len(unique),signature_classes=len(sig),collision_subspaces=ncoll,exact_subspace_orbits=count,collision_details=clusters))
        print({a:b for a,b in results[-1].items() if a!='collision_details'},flush=True)
    js=dict(result='PASS',levels=results,seconds=time.perf_counter()-st)
    open('r3_subspace_orbits.json','w').write(json.dumps(js,indent=2))
if __name__=='__main__':main()

"""Exact orbit census of all ternary three-input functions modulo affine
input, scalar output sign, and addition of an affine output function.

Canonicalize the degree filtration from 6 down to 2, carrying the stabilizer
of the chosen prefix. At each degree, enumerate every lift orbit under the
stabilizer. Orbit-stabilizer weights, times 81 affine output choices, must sum
to 3^27. This is exhaustive without enumerating 94 billion quotient words.
"""
import json,itertools,time,argparse
import numpy as np
import prime_atta_r3 as r

DEG=[np.flatnonzero(r.DEG==d) for d in range(6,1,-1)]
DIG=[np.array(list(itertools.product(range(3),repeat=len(j))),dtype=np.uint8) for j in DEG]
POW=[3**np.arange(len(j)-1,-1,-1,dtype=np.int32) for j in DEG]
FULL=606528
def group():
    V=np.array(list(itertools.product(range(3),repeat=9)),dtype=np.int16).reshape(-1,3,3)
    a,b,c=V[:,:,0],V[:,:,1],V[:,:,2]
    det=np.sum(a*np.cross(b,c),axis=1)%3
    V=V[det!=0];r.ck(len(V)==11232,'GL count')
    arr=((r.X3[None,:,:]@V.transpose(0,2,1))[:,None,:,:]+r.X3[None,:,None,:])%3
    P=(arr@np.array([9,3,1],dtype=np.int16)).reshape(-1,27).astype(np.uint8)
    r.ck(len(P)*2==FULL,'group count')
    return P
P=group()

def action(c,ids,level):
    j=DEG[level];p=P[ids//2];sign=(1+(ids%2)).astype(np.uint8)
    inv=r.IV3[:,j].astype(np.uint8);V=r.V3[j].astype(np.uint8)
    # sign multiplies truth at every permuted point; matrices reduced mod 3.
    pre=((c@r.V3)%3).astype(np.uint8)
    base=(pre[p]@inv*sign[:,None])%3
    M=(V[:,p].transpose(1,0,2)@inv*sign[:,None,None])%3
    return base,M

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='r3_affine_orbits.npz');args=p.parse_args();st=time.perf_counter()
    counts=np.zeros(len(DEG),dtype=np.int64);visits=np.zeros(len(DEG),dtype=np.int64)
    # Vectorize trivial-stabilizer subtrees: all remaining coordinates are free.
    reps=[];weights=[];trivial=0
    def visit(c,ids,level):
        nonlocal trivial
        visits[level]+=1
        j=DEG[level];dig=DIG[level];m=len(ids)
        if m==1:
            # No remaining input/scalar automorphism can identify lifts.
            ix=np.concatenate(DEG[level:]);d=len(ix)
            r.ck(d<=13,'large trivial subtree')
            vals=np.array(list(itertools.product(range(3),repeat=d)),dtype=np.uint8)
            block=np.broadcast_to(c,(len(vals),27)).copy();block[:,ix]=vals
            reps.append(block);weights.append(np.full(len(vals),FULL,dtype=np.int32))
            for k in range(level,len(DEG)):counts[k]+=3**sum(map(len,DEG[level:k+1]))
            trivial+=len(vals);return
        base,M=action(c,ids,level)
        seen=np.zeros(len(dig),dtype=bool)
        # Each complete lift orbit is enumerated once. For small stabilizers,
        # compute all actions simultaneously, then partition by orbit minima.
        if len(dig)*m<=2000000:
            images=((np.einsum('ai,gij->agj',dig,M,optimize=True)+base[None,:,:])%3)@POW[level]
            minima=images.min(1);reps_l=np.flatnonzero(minima==np.arange(len(dig)))
            r.ck(len(np.unique(minima))==len(reps_l),'orbit minima')
            for i in reps_l:
                ii=images[i];stab=ids[ii==i]
                r.ck(m%len(stab)==0,'orbit-stabilizer')
                r.ck(np.sum(minima==i)==m//len(stab),'lift orbit cover')
                cc=c.copy();cc[j]=dig[i];counts[level]+=1
                if level==len(DEG)-1:
                    reps.append(cc[None,:]);weights.append(np.array([FULL//len(stab)],dtype=np.int32))
                else:visit(cc,stab,level+1)
        else:
            for i in range(len(dig)):
                if seen[i]:continue
                ii=((dig[i]@M+base)%3)@POW[level]
                orbit=np.unique(ii);r.ck(i==orbit.min(),'minimal representative')
                r.ck(not np.any(seen[orbit]),'disjoint lift orbits')
                seen[orbit]=True;stab=ids[ii==i]
                r.ck(m==len(orbit)*len(stab),'large orbit-stabilizer')
                cc=c.copy();cc[j]=dig[i];counts[level]+=1
                if level==len(DEG)-1:
                    reps.append(cc[None,:]);weights.append(np.array([FULL//len(stab)],dtype=np.int32))
                else:visit(cc,stab,level+1)
            r.ck(seen.all(),'lift completion')
        if level<=1:print('prefix finished',level,c.tolist(),'cumulative orbit counts',counts.tolist(),flush=True)
    visit(np.zeros(27,dtype=np.uint8),np.arange(FULL,dtype=np.int32),0)
    reps=np.concatenate(reps);weights=np.concatenate(weights)
    r.ck(len(reps)==counts[-1],'representative count')
    r.ck(int(weights.sum(dtype=np.int64))==3**23,'quotient orbit weights')
    r.ck(81*int(weights.sum(dtype=np.int64))==3**27,'full function coverage')
    np.savez_compressed(args.out,coefficients=reps,orbit_weights=weights)
    result=dict(representatives=len(reps),orbit_counts_by_degree=dict(zip(map(str,range(6,1,-1)),map(int,counts))),trivial_stabilizer_representatives=trivial,
                orbit_weight_hist=r.hist(weights),weighted_quotient_count=int(weights.sum(dtype=np.int64)),weighted_function_count=81*int(weights.sum(dtype=np.int64)),seconds=round(time.perf_counter()-st,3))
    print(json.dumps(result,indent=2),flush=True);open('r3_affine_orbits.json','w').write(json.dumps(result,indent=2))
if __name__=='__main__':main()

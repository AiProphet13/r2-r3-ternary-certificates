"""Complete ordered reachable-subspace flag tree, quotient affine functions.
Fix V1, then take extension lines modulo V under the inherited stabilizer.
No assumption on degree growth, no assumption of free group action.
"""
import numpy as np,itertools,json,time
import prime_atta_r3 as r
from r3_affine_orbits import P

Q=np.flatnonzero(r.DEG>=2); VT=r.V3[Q].astype(np.uint8); IQ=r.IV3[:,Q].astype(np.uint8)
LIN=r.X3.T.astype(np.uint8); PW=3**np.arange(22,-1,-1,dtype=np.int64)
G=len(P)
def ck(a,msg):r.ck(a,msg)
def dig(k):
    return np.array(list(itertools.product(range(3),repeat=k)),dtype=np.uint8)
def proj(k):
    a=dig(k)
    nonzero=np.any(a,axis=1)
    a=a[nonzero];return a[a[np.arange(len(a)),np.argmax(a!=0,axis=1)]==1]
def rref(B):
    B=B.copy().astype(np.int16)%3;k=0;piv=[]
    for j in range(B.shape[1]):
        v=np.flatnonzero(B[k:,j])
        if not len(v):continue
        i=k+int(v[0]);B[[k,i]]=B[[i,k]];B[k]=B[k]*B[k,j]%3
        for l in range(len(B)):
            if l!=k:B[l]=(B[l]-B[l,j]*B[k])%3
        piv.append(j);k+=1
        if k==len(B):break
    return B[:k].astype(np.uint8),np.array(piv,dtype=np.int16)
def reduce(X,B,piv):
    # use int16 to prevent unsigned underflow
    return (X.astype(np.int16)-X[...,piv].astype(np.int16)@B.astype(np.int16))%3 if len(B) else X
def normalize(X):
    X=np.asarray(X,dtype=np.int16)%3
    sign=np.take_along_axis(X,np.argmax(X!=0,axis=-1)[...,None],axis=-1)
    return (X*sign)%3
def code(X):return X@PW
def candidates(B,piv):
    k=len(B);D=proj(k+3)
    basis=np.vstack([LIN,(B@VT)%3])
    M=(D@basis)%3;S=(M*M)%3;raw=S@IQ%3
    R=normalize(reduce(raw,B,piv));ids=code(R)
    uniq,i=np.unique(ids,return_index=True);valid=uniq!=0
    return uniq[valid],R[i[valid]].astype(np.uint8),M[i[valid]],raw[i[valid]]
def stabilizer(B,piv,S):
    keep=np.ones(len(S),bool)
    for row in B:
        ix=np.flatnonzero(keep)
        t=(row@VT)%3;v=t[P[S[ix]]]@IQ%3
        keep[ix]=~np.any(reduce(v,B,piv),axis=1)
    return S[keep]
def extensions(B,piv,S):
    ids,vec,M,raw=candidates(B,piv)
    lookup={int(v):i for i,v in enumerate(ids)}
    seen=np.zeros(len(ids),bool);out=[]
    for i,v in enumerate(vec):
        if seen[i]:continue
        t=(v@VT)%3;images=t[P[S]]@IQ%3
        keys=code(normalize(reduce(images,B,piv)))
        uniq=np.unique(keys);inds=np.array([lookup[int(x)] for x in uniq])
        ck(not np.any(seen[inds]),'disjoint extension orbit')
        ck(int(ids[i])==int(uniq[0]),'minimum representative')
        seen[inds]=True
        sub=S[keys==ids[i]]
        ck(len(S)==len(sub)*len(uniq),'extension orbit stabilizer')
        BB,pp=rref(np.vstack([B,v]))
        ck(len(BB)==len(B)+1,'rank increment')
        out.append((BB,pp,sub,M[i],raw[i],len(uniq)))
    ck(seen.all(),'extension coverage')
    return out,len(ids)
def main():
    st=time.perf_counter()
    # Canonical initial square x², direction-line transitivity.
    B,piv=rref(((LIN[0]*LIN[0])@IQ%3)[None,:]);S=stabilizer(B,piv,np.arange(G,dtype=np.int32))
    ck(len(S)==23328,'V1 stabilizer')
    trees=[[(B,piv,S,[LIN[0]])]];stats=[]
    for k in range(1,4):
        nxt=[];raw=0;gcounts=[]
        for B,piv,S,path in trees[-1]:
            ex,n=extensions(B,piv,S);raw+=n
            for BB,pp,SS,M,rr,sz in ex:
                # At V2 use FULL subspace stabilizer, which can forget
                # the V1 order without losing any functions.
                if k==1:SS=stabilizer(BB,pp,np.arange(G,dtype=np.int32))
                gcounts.append(len(SS))
                nxt.append((BB,pp,SS,path+[M]))
        trees.append(nxt)
        d=dict(dimension=k+1,flag_representatives=len(nxt),parent_extension_candidates=raw,stabilizer_hist=r.hist(gcounts),distinct_RREF=len({x[0].tobytes() for x in nxt}))
        print(d,flush=True);stats.append(d)
        if k==1:ck(len(nxt)==2,'V2 reps')
    import pickle
    with open('r3_five_tree.pkl','wb') as f:pickle.dump(trees,f)
    print('tree seconds',time.perf_counter()-st,flush=True)
    open('r3_five_tree.json','w').write(json.dumps(dict(stats=stats,seconds=time.perf_counter()-st),indent=2))
if __name__=='__main__':main()

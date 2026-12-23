"""Complete function-orbit membership and transformation lookup.
Build high signature table (59,049) then low tables (16 x 2,187 x 729).
Each entry carries the stabilizer-chain orbit ID; check weighted counts
against independently enumerated orbit census.
"""
import numpy as np,time,json
import prime_atta_r3 as r
from r3_affine_orbits import P,FULL
from r3_five_tree import Q,VT
H=np.flatnonzero(r.DEG>=4);D3=np.flatnonzero(r.DEG==3);D2=np.flatnonzero(r.DEG==2);L=np.r_[D3,D2]
IH=r.IV3[:,H].astype(np.uint8);I3=r.IV3[:,D3].astype(np.uint8);I2=r.IV3[:,D2].astype(np.uint8);IL=r.IV3[:,L].astype(np.uint8)
PH=3**np.arange(9,-1,-1,dtype=np.int64);P3=3**np.arange(6,-1,-1,dtype=np.int32);P2=3**np.arange(5,-1,-1,dtype=np.int32);PL=3**np.arange(12,-1,-1,dtype=np.int64)
HQ=np.searchsorted(Q,H)
from r3_five_tree import dig
D2V=dig(6)
F=np.load('r3_affine_orbits.npz');C=F['coefficients'].astype(np.uint8);W=F['orbit_weights']
def signed_transform(t,ids,I):
    return (t[P[ids//2]]@I*(1+ids%2).astype(np.uint8)[:,None])%3
def full_images(t,I):
    positive=t[P]@I%3
    return np.stack((positive,2*positive%3),axis=1).reshape(-1,I.shape[1])
def build():
    st=time.perf_counter();highs=np.unique(C[:,H],axis=0);assert len(highs)==16
    hc=np.full(3**10,-1,np.int8);hg=np.full(3**10,-1,np.int32)
    low=np.full((16,2187,729),-1,np.int32);g2table=np.full_like(low,-1);g3table=np.full((16,2187),-1,np.int32)
    group=np.arange(FULL,dtype=np.int32)
    for i,h in enumerate(highs):
        cv=np.zeros(27,np.uint8);cv[H]=h;t=cv@r.V3.astype(np.uint8)%3
        v=full_images(t,IH);key=v@PH
        uni,sel=np.unique(key,return_index=True);assert np.all(hc[uni]==-1)
        hc[uni]=i;hg[uni]=sel
        S=group[key==h@PH];assert len(S)*len(uni)==FULL
        members=np.flatnonzero(np.all(C[:,H]==h,axis=1));d3s=np.unique(C[members][:,D3],axis=0)
        assert len(d3s)>0
        for d3 in d3s:
            ids=members[np.all(C[members][:,D3]==d3,axis=1)]
            cv[D3]=d3;t=cv@r.V3.astype(np.uint8)%3
            images=signed_transform(t,S,I3)@P3
            d3codes,im=np.unique(images,return_index=True);G3=S[im]
            assert np.all(g3table[i,d3codes]==-1)
            g3table[i,d3codes]=G3
            T=S[images==d3@P3];assert len(T)*len(d3codes)==len(S)
            # Cover the canonical degree-3 prefix's complete quadratic lifts.
            qid=np.full(729,-1,np.int32);qg=qid.copy()
            for j in ids:
                t2=C[j]@r.V3.astype(np.uint8)%3
                qcodes,s2=np.unique(signed_transform(t2,T,I2)@P2,return_index=True)
                assert len(qcodes)* (FULL//int(W[j]))==len(T)
                assert np.all(qid[qcodes]==-1)
                qid[qcodes]=j;qg[qcodes]=T[s2]
            assert np.all(qid>=0)
            # Pull each canonical quadratic lift forward along a selected
            # degree-three transporter to fill entire low coefficient table.
            perm=P[G3//2]
            sign=(1+G3%2).astype(np.uint8)
            base=(t[perm]@I2*sign[:,None])%3
            M=(r.V3[D2].astype(np.uint8)[:,perm].transpose(1,0,2)@I2*sign[:,None,None])%3
            im2=((np.einsum('ai,gij->gaj',D2V,M,optimize=True)+base[:,None,:])%3)@P2
            assert np.all(np.sort(im2,axis=1)==np.arange(729))
            low[i,d3codes[:,None],im2]=qid[None,:]
            g2table[i,d3codes[:,None],im2]=qg[None,:]
        assert np.all(low[i]>=0) and np.all(g2table[i]>=0)
        print('lookup high',i+1,'of 16','orbits',len(members),'stabilizer',len(S),'seconds',round(time.perf_counter()-st,2),flush=True)
    assert np.all(hc>=0)
    # Independent weighted reconciliation by explicit table multiplicities.
    count=np.zeros(len(C),np.int64)
    for i in range(16):
        count+=np.bincount(low[i].ravel(),minlength=len(C))*int(np.sum(hc==i))
    assert np.array_equal(count,W)
    # Precompute inverse high normalizer on the lower coefficient block.
    hightrans=np.empty((3**10,len(Q),len(L)),np.uint8)
    for off in range(0,len(hg),4096):
        g=hg[off:off+4096];ip=np.argsort(P[g//2],axis=1)
        hightrans[off:off+len(g)]=(VT[:,ip].transpose(1,0,2)@IL*(1+g%2).astype(np.uint8)[:,None,None])%3
    np.savez('r3_lookup_metadata.npz',hc=hc,hg=hg,highs=highs)
    # Memmap files are scratch indices, not mandatory certificate artifacts.
    np.save('r3_low_lookup.npy',low);np.save('r3_low_g2.npy',g2table);np.save('r3_low_g3.npy',g3table);np.save('r3_high_transform.npy',hightrans)
    js=dict(result='PASS',high_signatures=len(hc),low_table_entries=int(low.size),reconciled_orbit_weights=len(count),weighted_quotient=int(count.sum()),seconds=time.perf_counter()-st)
    print(js,flush=True);open('r3_function_lookup.json','w').write(json.dumps(js,indent=2))
class Lookup:
    def __init__(self):
        m=np.load('r3_lookup_metadata.npz');self.hc=m['hc'];self.hg=m['hg'];self.low=np.load('r3_low_lookup.npy',mmap_mode='r');self.g2=np.load('r3_low_g2.npy',mmap_mode='r');self.g3=np.load('r3_low_g3.npy',mmap_mode='r');self.trans=np.load('r3_high_transform.npy',mmap_mode='r')
    def lookup(self,q,details=False):
        q=np.asarray(q,dtype=np.uint8);h=q[:,HQ]@PH;hi=self.hc[h]
        v=np.einsum('ni,nij->nj',q,self.trans[h],optimize=True)%3
        a=v[:,:7]@P3;b=v[:,7:]@P2
        ids=self.low[hi,a,b]
        if details:return ids,self.hg[h],self.g3[hi,a],self.g2[hi,a,b]
        return ids
if __name__=='__main__':
    build()
    lut=Lookup();got=np.concatenate([lut.lookup(C[i:i+5000][:,Q]) for i in range(0,len(C),5000)])
    assert np.array_equal(got,np.arange(len(C)))
    print('canonical ID replay',len(got),flush=True)

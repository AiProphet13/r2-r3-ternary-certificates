"""Reconstruct actual affine readouts, replay gates, and transform each
discovered circuit to its precise canonical orbit representative.
The six-gate upper certificate covers remaining exact-six orbits.
"""
import json,time
import numpy as np
import prime_atta_r3 as r
from r3_five_tree import Q,VT
from r3_function_lookup import C,W,Lookup,P
AIDX=np.flatnonzero(r.DEG<2)
LIN=np.vstack((np.ones(27,dtype=np.uint8),r.X3.T.astype(np.uint8)))
def pivots(bank):
    M=bank.copy().astype(np.int16);row=0;cols=[]
    for j in range(27):
        ix=np.flatnonzero(M[row:,j])
        if not len(ix):continue
        k=int(ix[0])+row;M[[row,k]]=M[[k,row]];M[row]=M[row]*M[row,j]%3
        for l in range(len(M)):
            if l!=row:M[l]=(M[l]-M[l,j]*M[row])%3
        cols.append(j);row+=1
        if row==len(bank):break
    assert row==len(bank)
    return np.array(cols,dtype=np.int16)
def factor(bank):
    col=pivots(bank)
    return col,r.invmat(bank[:,col].astype(np.int16)).astype(np.uint8)
def solve(y,bank,fac):
    col,inv=fac
    w=y[...,col]@inv%3
    assert np.array_equal(w@bank%3,y)
    return w
def main():
    st=time.perf_counter();a=np.load('r3_five_witnesses.npz');cost=a['cost'];src=a['source_quotient'];inputs=a['gate_input_truth'];hit=np.flatnonzero(cost<=5)
    # Build output and all actual gate input coefficient readouts by grouping
    # each distinct circuit. Cache common prefixes.
    cache={b'':(LIN,factor(LIN),np.zeros((5,9),np.uint8))}
    input_weights=np.zeros((len(hit),5,9),np.uint8);out_weights=np.zeros((len(hit),9),np.uint8);source_truth=np.empty((len(hit),27),np.uint8)
    groups={}
    for i,j in enumerate(hit):
        p=inputs[j,:cost[j]].tobytes();groups.setdefault(p,[]).append(i)
    def get(path):
        if path in cache:return cache[path]
        bank,fac,weight=get(path[:-27]);d=len(path)//27;M=np.frombuffer(path[-27:],dtype=np.uint8)
        w=solve(M,bank,fac)
        s=(w@bank%3)**2%3
        nb=np.vstack((bank,s));ww=weight.copy();ww[d-1,:len(w)]=w
        vv=(nb,factor(nb),ww);cache[path]=vv;return vv
    for path,g in groups.items():
        bank,fac,weight=get(path);ix=np.array(g);j=hit[ix]
        t=src[j]@VT%3;w=solve(t,bank,fac)
        source_truth[ix]=w@bank%3;out_weights[ix,:len(bank)]=w;input_weights[ix]=weight
    print('explicit source circuits',len(hit),'unique paths',len(groups),'verified distinct gate prefixes',len(cache)-1,flush=True)
    # Compose exact transporters and signed output correction; replay every
    # saved circuit on canonical input coordinates, not merely compare ID.
    lut=Lookup();got=[];maps=np.empty((len(hit),27),np.uint8);signs=np.empty(len(hit),np.uint8);aff=np.empty((len(hit),4),np.uint8)
    used=np.zeros(len(P),bool)
    for off in range(0,len(hit),4096):
        j=hit[off:off+4096];k=len(j);sl=slice(off,off+k)
        ids,h,g3,g2=lut.lookup(src[j],True);assert np.array_equal(ids,j)
        used[h//2]=True;used[g3//2]=True;used[g2//2]=True
        # forward transport of representative to candidate: P2[P3[Ph]].
        ph=P[h//2];p3=P[g3//2];p2=P[g2//2];p=np.take_along_axis(p2,np.take_along_axis(p3,ph,axis=1),axis=1)
        inv=np.argsort(p,axis=1).astype(np.uint8);sg=((1+h%2)*(1+g3%2)*(1+g2%2)%3).astype(np.uint8)
        actual=np.take_along_axis(source_truth[sl],inv,axis=1)*sg[:,None]%3
        target=C[j]@r.V3.astype(np.uint8)%3
        diff=(target.astype(np.int16)-actual)%3;dcoef=diff@r.IV3%3
        assert not np.any(dcoef[:,Q])
        replay=(actual+dcoef[:,AIDX]@r.V3[AIDX])%3
        assert np.array_equal(replay,target)
        maps[sl]=inv;signs[sl]=sg;aff[sl]=dcoef[:,AIDX];got.append(k*27)
    # Independent check that all selected group permutations really are
    # invertible affine maps, plus all composed inverses.
    def check_maps(p):
        b=r.X3[p[:,0]];A=np.stack([r.X3[p[:,9]]-b,r.X3[p[:,3]]-b,r.X3[p[:,1]]-b],axis=2)%3
        expected=((r.X3[None,:,:]@A.transpose(0,2,1)+b[:,None,:])%3)@np.array([9,3,1])
        assert np.array_equal(expected,p) and np.all(np.sort(p,axis=1)==np.arange(27))
    check_maps(P[used]);check_maps(maps)
    np.savez_compressed('r3_five_explicit_programs.npz',atlas_index=hit,gate_count=cost[hit],gate_input_readout=input_weights,output_readout=out_weights,input_map=maps,sign=signs,affine_output_coeff=aff)
    js=dict(result='PASS',replayed_orbits=len(hit),truth_entries=sum(got),distinct_circuit_paths=len(groups),distinct_gate_prefixes=len(cache)-1,selected_affine_permutations=int(used.sum()),seconds=time.perf_counter()-st)
    print(js,flush=True);open('r3_five_replay.json','w').write(json.dumps(js,indent=2))
if __name__=='__main__':main()

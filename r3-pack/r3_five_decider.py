"""Exhaust all circuits of at most five squares using reachable subspace
flags. Check every output line/coset against the complete affine orbit index.
No template restriction. Every hit retains a real circuit and output.
"""
import json,time,pickle
import numpy as np
import prime_atta_r3 as r
from r3_five_tree import Q,VT,IQ,G,extensions,dig,rref,reduce
from r3_function_lookup import Lookup,C,W
N=len(C);TOPQ=int(np.flatnonzero(Q==r.TOP)[0])
def main():
    st=time.perf_counter();lut=Lookup()
    with open('r3_five_tree.pkl','rb') as f:tree=pickle.load(f)
    nodes=[[]]
    for level in tree:
        uniq={}
        for node in level:uniq.setdefault(node[0].tobytes(),node)
        nodes.append(list(uniq.values()))
    best=np.full(N,6,np.uint8);ct=np.zeros((N,5,27),np.uint8);src=np.zeros((N,len(Q)),np.uint8)
    def mark(q,paths,d):
        ids=lut.lookup(q)
        uniq,idx=np.unique(ids,return_index=True)
        m=best[uniq]>d;ii=idx[m];u=uniq[m]
        best[u]=d;src[u]=q[ii]
        if d:ct[u,:d,:]=paths[ii] if paths.ndim==3 else paths[None,:,:]
    stats=[]
    mark(np.zeros((1,23),np.uint8),np.empty((0,27),np.uint8),0)
    for d in range(1,5):
        for B,piv,S,path in nodes[d]:
            q=dig(d)@B%3
            mark(q,np.array(path,np.uint8),d)
        stats.append(dict(depth=d,distinct_RREF_nodes=len(nodes[d]),covered=int(np.sum(best<=d)),weighted_functions=int(W[best<=d].sum(dtype=np.int64))*81))
        print(stats[-1],flush=True)
    # Enumerate extension-line orbits for every retained V4. This represents
    # every possible fifth square modulo the parent V4 and output sign.
    # A candidate raw square and +/- its normalized residual generate the
    # same set of output orbits modulo sign and the V4 readout.
    parent_data=[];total_ex=0;raw_ex=0;deg6_ex=0
    for i,(B,piv,S,path) in enumerate(nodes[4]):
        ex,raw=extensions(B,piv,S)
        raw_ex+=raw;total_ex+=len(ex)
        M=np.array([x[3] for x in ex],np.uint8)
        R=np.array([x[4] for x in ex],np.uint8)
        deg6_ex+=int(np.sum(R[:,TOPQ]!=0))
        parent_data.append((B,np.array(path,np.uint8),M,R))
    print('V4 parents',len(parent_data),'fifth extension orbits',total_ex,'raw lines',raw_ex,'degree-six extension reps',deg6_ex,flush=True)
    # Degree-six branch first. Earlier depths cannot have degree-six outputs;
    # nonetheless explicitly check all 81 shifts and filter actual output
    # rather than assuming a degree bound.
    topmask=C[:,r.TOP]!=0;qm=dig(4)
    phase_stats=[]
    for phase in ('A','BC'):
        t=time.perf_counter();tested=0
        for j,(B,path,M,R) in enumerate(parent_data):
            shifts=qm@B%3
            q=(R[:,None,:]+shifts[None,:,:])%3
            mask=q[:,:,TOPQ]!=0
            if phase!='A':mask=~mask
            i,k=np.where(mask);tested+=len(i)
            if not len(i):continue
            q0=q[i,k];paths=np.concatenate((np.broadcast_to(path,(len(i),4,27)),M[i,None,:]),axis=1)
            mark(q0,paths,5)
        missing=int(np.sum((best==6)&topmask))
        phase_stats.append(dict(phase=phase,candidates_tested=tested,covered=int(np.sum(best<=5)),degree6_orbits_covered=int(np.sum((best<=5)&topmask)),degree6_missing=missing,seconds=time.perf_counter()-t))
        print(phase_stats[-1],flush=True)
    # Explicit all-orbit census. Upper certificate six and exact <=5 search
    # imply every unhit is exactly six, every first-hit depth exact.
    weighted={str(k):int(W[best==k].sum(dtype=np.int64))*81 for k in range(7)}
    orbit_hist={str(k):int(np.sum(best==k)) for k in range(7)}
    assert sum(weighted.values())==3**27
    assert np.all(best[topmask]>=5)
    missing=np.flatnonzero(best==6)
    print('exact orbit histogram',orbit_hist,'weighted function histogram',weighted,flush=True)
    np.savez_compressed('r3_five_witnesses.npz',cost=best,gate_input_truth=ct,source_quotient=src)
    # Every orbit's exact result is indexed by the original atlas ID.
    branch={}
    for lab,m in [('A_degree6',topmask),('B_degree5',(~topmask)&np.any(C[:,r.D5]!=0,axis=1)),('C_degree_le4',(~topmask)&~np.any(C[:,r.D5]!=0,axis=1))]:
        branch[lab]=dict(orbits=int(m.sum()),orbit_hist={str(k):int(np.sum(m&(best==k))) for k in range(7)},weighted_hist={str(k):int(W[m&(best==k)].sum(dtype=np.int64))*81 for k in range(7)})
    js=dict(result='PASS',tree_depths=stats,V4_distinct_RREF=len(parent_data),fifth_extension_flag_orbits=total_ex,fifth_raw_projective_lines=raw_ex,degree6_extension_reps=deg6_ex,
            phase_stats=phase_stats,orbit_hist=orbit_hist,weighted_hist=weighted,branches=branch,worst_case=int(best.max()),missing_orbit_count=len(missing),missing_atlas_indices=missing.tolist(),seconds=time.perf_counter()-st)
    open('r3_five_decider.json','w').write(json.dumps(js,indent=2));print({k:v for k,v in js.items() if k!='missing_atlas_indices'},flush=True)
if __name__=='__main__':main()

"""Test every affine-orbit representative with two-fold, parallel absorption,
affine then arbitrary triple-fold gauge. Persist reproducible witnesses.
"""
import json,time
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb
import chained_fold as ch
import threshold_six as th
import triple_gauge as tg

def weighted_hist(v,w):
    return {int(k):int(w[v==k].sum(dtype=np.int64))*81 for k in np.unique(v)}
def main():
    st=time.perf_counter();F=np.load('r3_affine_orbits.npz');c=F['coefficients'];w=F['orbit_weights'];f=r.truth(c)
    layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    two=ch.two(lut,f,verbose=True);bt=two[0].copy()
    v=ch.verify_two(f,two,lut,cost,witness,reachable)
    hist=weighted_hist(bt,w);print('global two-fold weighted counts',hist,flush=True)
    data=dict(representatives=len(f),weighted_functions=int(w.sum(dtype=np.int64))*81,
              two_fold_orbit_hist=r.hist(bt),two_fold_exact_weighted_hist=hist,
              two_fold_degree6_exact_weighted_hist=weighted_hist(bt[c[:,r.TOP]!=0],w[c[:,r.TOP]!=0]),
              two_fold_replayed_entries=v['replayed_truth_entries'])
    best=bt.copy();ids=np.flatnonzero(best>6)
    print('parallel fold residual input',len(ids),flush=True)
    # Fully search parallel template on remaining orbits. Save actual maps
    # and choice; first witness at <=6 is sufficient for universal proof.
    pp,pm,pj=th.cutoff(lut,f[ids],all_forms=True)
    qb.verify(lut,f[ids],pp,pm,pj,cost,witness,reachable)
    best[ids]=np.minimum(best[ids],pp)
    data['after_parallel_orbit_hist']=r.hist(best);data['after_parallel_weighted_hist']=weighted_hist(best,w)
    print('parallel folded',r.hist(best),flush=True)
    ix=np.flatnonzero(best>6)
    print('affine triple-fold residual input',len(ix),flush=True)
    tt=ch.triple(lut,f[ix],all_shifts=False);aff_ex=ch.verify_triple(f[ix],tt,cost,witness,reachable)
    best[ix]=np.minimum(best[ix],tt[0])
    print('affine triple folded',r.hist(best),flush=True)
    data.update(after_affine_triple_orbit_hist=r.hist(best),after_affine_triple_weighted_hist=weighted_hist(best,w),
                affine_triple_input_indices=ix.tolist(),affine_triple_witnesses=aff_ex)
    ix2=np.flatnonzero(best>6)
    print('arbitrary triple-fold residual input',len(ix2),flush=True)
    ex,counts=tg.search(f[ix2],lut,cost,witness,reachable)
    for i,q in enumerate(ex):
        if q is not None:best[ix2[i]]=min(best[ix2[i]],q['count'])
    hard=np.flatnonzero(best>6)
    data.update(arbitrary_triple_input_indices=ix2.tolist(),arbitrary_triple_witnesses=ex,arbitrary_triple_search_results=counts,
                final_orbit_hist=r.hist(best),final_weighted_hist=weighted_hist(best,w),
                residual_indices=hard.tolist(),residual_coefficients=c[hard].tolist(),residual_truth_tables=f[hard].tolist(),
                result='PASS' if not len(hard) else 'RESIDUAL',seconds=round(time.perf_counter()-st,3))
    np.savez_compressed('r3_six_witnesses.npz',counts=best,two_counts=bt,two_charts=two[1],two_g=two[2],two_k=two[3],two_rr=two[4],parallel_indices=ids,parallel_counts=pp,parallel_maps=pm,parallel_forms=pj)
    open('r3_six_certificate.json','w').write(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if k not in ['affine_triple_witnesses','arbitrary_triple_witnesses','residual_coefficients','residual_truth_tables','arbitrary_triple_search_results','affine_triple_input_indices','arbitrary_triple_input_indices']},flush=True)
if __name__=='__main__':main()

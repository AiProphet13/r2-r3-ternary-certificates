"""Audit every exact-six orbit of reduced polynomial degree <=4:
exact two-input restrictions on all 39 affine hyperplanes; independently
replay stored six-gate witnesses and report minimal-degree example.
"""
import json,time
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb
import chained_fold as ch

def normal_planes():
    normals=r.X3[np.any(r.X3,axis=1)];normals=normals[normals[np.arange(len(normals)),np.argmax(normals!=0,axis=1)]==1]
    out=[]
    for n in normals:
        ker=r.X3[(r.X3@n)%3==0];u=ker[np.any(ker,axis=1)][0]
        v=next(v for v in ker if not any(np.array_equal(v,k*u%3) for k in range(3)))
        w=r.X3[(r.X3@n)%3==1][0];m=r.perm(np.column_stack([u,v,w]))
        out.append((n,m))
    r.ck(len(out)==13,'projective normals')
    return out

def main():
    t=time.perf_counter();F=np.load('r3_affine_orbits.npz');C=F['coefficients'];W=F['orbit_weights'];K=np.load('r3_five_witnesses.npz')['cost'];U=np.load('r3_six_witnesses.npz')
    deg=np.max(np.where(C!=0,r.DEG[None,:],0),axis=1);ids=np.flatnonzero((K==6)&(deg<=4))
    r.ck(len(ids)==24,'low degree count')
    f=r.truth(C[ids]);layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    # Exact cost of any bivariate function is its quotient-line containment
    # cost in a reachable bank, already established by unrestricted BFS.
    normals=normal_planes()
    planes=np.stack([f[:,p].reshape(-1,9,3).transpose(0,2,1) for n,p in normals],axis=1)
    pt=qb.qpt(planes);pc=np.array([cost[s.BITS[int(i)]] for i in pt.ravel()]).reshape(len(ids),13,3)
    ex=[]
    # Verify every stored six-square recipe for these particular targets.
    twom=U['two_counts'][ids]<=6
    if twom.any():
        ix=ids[twom];res=(U['two_counts'][ix],U['two_charts'][ix],U['two_g'][ix],U['two_k'][ix],U['two_rr'][ix],None)
        two=ch.verify_two(f[twom],res,lut,cost,witness,reachable,True)
        for a in two['examples']:a['atlas_id']=int(ix[int(a['index'])]);a['mode']='chained_two';ex.append(a)
    ix=ids[~twom]
    if len(ix):
        pi=U['parallel_indices'];pos={int(x):i for i,x in enumerate(pi)};pars=[int(j) for j in ix if int(j) in pos and U['parallel_counts'][pos[int(j)]]<=6]
        if pars:
            ii=np.array(pars);pp=np.array([pos[int(j)] for j in ii])
            res=qb.verify(lut,r.truth(C[ii]),U['parallel_counts'][pp],U['parallel_maps'][pp],U['parallel_forms'][pp],cost,witness,reachable,save_examples=24)
            for a in res:a['atlas_id']=int(ii[int(a['index'])]);a['mode']='parallel';ex.append(a)
        rest=set(map(int,ix))-set(pars)
        if rest:
            cert=json.load(open('r3_six_certificate.json'))
            for j,a in zip(cert['arbitrary_triple_input_indices'],cert['arbitrary_triple_witnesses']):
                if int(j) not in rest:continue
                norm=r.truth(C[int(j):int(j)+1])[0,np.array(a['coordinate_new_to_old'])]
                ap,u,v,B=s.verify_subspace_program(a['square_inputs'],a['slice_readouts'])
                z=np.arange(3,dtype=np.int16);S=(z+B[:,None])**2%3
                got=(a['g']*(ap[:,None]+(z+u[:,None]+S)**2+(-z+v[:,None]+S)**2)+a['e']*S+a['w']*z)%3
                r.ck(np.array_equal(got.reshape(27),norm),'triple')
                a['atlas_id']=int(j);a['mode']='triple';ex.append(a)
    r.ck(len(ex)==len(ids),'all stored recipes audited')
    stats=[]
    for i,j in enumerate(ids):
        stat=dict(atlas_id=int(j),degree=int(deg[j]),orbit_weight=int(W[j])*81,polynomial_terms=[dict(exponents=r.EX3[h].tolist(),coefficient=int(C[j,h])) for h in np.flatnonzero(C[j])],
          restriction_cost_hist=r.hist(pc[i].ravel()),normal_family_hist=r.hist(np.max(pc[i],axis=1)),normal_family_minima=r.hist(np.min(pc[i],axis=1)),all_families_have_a_three=bool(np.all(np.max(pc[i],axis=1)==3)),
          plane_costs=pc[i].tolist(),truth=f[i].tolist())
        stats.append(stat)
    js=dict(result='PASS',orbits=len(ids),degree_hist=r.hist(deg[ids]),weighted_by_degree={str(k):int(W[ids[deg[ids]==k]].sum())*81 for k in np.unique(deg[ids])},
            normals=[n.tolist() for n,p in normals],planes_evaluated=int(pc.size),plane_cost_hist=r.hist(pc.ravel()),
            all_direction_has_three_count=int(np.sum(np.all(np.max(pc,axis=2)==3,axis=1))),replayed_six_entries=len(ex)*27,
            records=stats,circuits=ex,seconds=round(time.perf_counter()-t,3))
    open('r3_low_degree_audit.json','w').write(json.dumps(js,indent=2))
    print({k:v for k,v in js.items() if k not in ['records','circuits','normals']})
    for j in [29,259]:
        a=next(st for st in stats if st['atlas_id']==j)
        print('orbit',j,'restriction histogram',a['restriction_cost_hist'],'family maxima',a['normal_family_hist'])
if __name__=='__main__':main()

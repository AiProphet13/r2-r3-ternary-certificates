"""Independent direct affine-plus-square circuit replay for every orbit.
No search in this verifier: use stored chart, gauge and bank witnesses.
The bank catalogue is deterministically regenerated and each bank is actually
evaluated; readouts are solved as GF(3) linear combinations, not assumed."""
import json,time
from collections import defaultdict
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb
from chained_fold import Z,recover_two

def check_affine_maps(m):
    # Evaluate permutation against the affine map determined by the origin
    # and the three unit vectors; distinct image points force invertibility.
    b=r.X3[m[:,0]]
    D=np.stack([r.X3[m[:,9]],r.X3[m[:,3]],r.X3[m[:,1]]],axis=1)-b[:,None,:]
    x=(r.X3[None,:,:]@D+b[:,None,:])%3
    got=x@np.array([9,3,1],dtype=np.int16)
    r.ck(np.array_equal(got,m),'not affine')
    r.ck(np.all(np.sort(m,axis=1)==np.arange(27)),'not bijective')

def replay_bank(T,counts,fold_count,cost,witness,reachable):
    groups=defaultdict(list)
    qs=((T@r.IV2)%3)[:,:,s.QIDX]@s.POW
    for i,p in enumerate(qs):
        mask=s.submask_for(p);S=witness[mask]
        r.ck(cost[mask]+fold_count==counts[i],'wrong gate count');groups[S].append(i)
    actual=np.empty_like(T);checked_sq=0
    for S,inds in groups.items():
        ix=np.array(inds);gs=s.witness_squares(S,reachable)
        bank=r.LIN2.copy()
        for inner,out in gs:
            w=s.solve(bank,inner);g=(w@bank%3)**2%3
            r.ck(np.array_equal(g,out),'square replay')
            bank=np.vstack((bank,g));checked_sq+=1
        M=bank.copy();rr=0;piv=[]
        for j in range(9):
            v=np.flatnonzero(M[rr:,j])
            if not len(v):continue
            i=rr+int(v[0]);M[[i,rr]]=M[[rr,i]]
            M[rr]=M[rr]*M[rr,j]%3
            for k in range(len(M)):
                if k!=rr:M[k]=(M[k]-M[k,j]*M[rr])%3
            piv.append(j);rr+=1
            if rr==len(M):break
        r.ck(rr==len(bank),'independent bank')
        weights=T[ix][:,:,piv]@r.invmat(bank[:,piv])%3
        actual[ix]=weights@bank%3
    r.ck(np.array_equal(actual,T),'readouts')
    return actual,len(groups),checked_sq
def main():
    st=time.perf_counter();F=np.load('r3_affine_orbits.npz');W=np.load('r3_six_witnesses.npz')
    result=json.load(open('r3_six_certificate.json'));f=r.truth(F['coefficients']);n=len(f);counts=W['counts'];done=np.zeros(n,dtype=bool)
    layers,reachable,cost,witness=s.bfs()
    # Two-fold component, only certified <=6.
    ix=np.flatnonzero(W['two_counts']<=6);m=r.CHARTS[W['two_charts'][ix]];check_affine_maps(m)
    norm=np.take_along_axis(f[ix],m,axis=1);A,bf,cf=((norm.reshape(-1,9,3)@r.IVZ)%3).transpose(2,0,1)
    g=W['two_g'][ix,None].astype(np.int16);k=W['two_k'][ix,None].astype(np.int16);rr=W['two_rr'][ix].astype(np.int16)
    ap,B,C=recover_two(A,bf,cf,rr,g,k)
    v,banks,sq=replay_bank(np.stack([ap,B,C],axis=1),counts[ix],2,cost,witness,reachable)
    ap,B,C=v.transpose(1,0,2)
    s1=(Z+B[:,:,None])**2%3;s2=(Z+C[:,:,None]+s1)**2%3
    got=(ap[:,:,None]+k[:,:,None]*Z+g[:,:,None]*s2)%3
    r.ck(np.array_equal(got.reshape(-1,27),norm),'two-fold output')
    done[ix]=True;print('direct two-fold circuits',len(ix),'banks',banks,flush=True)
    two_count=len(ix)
    # Parallel component.
    mask=W['parallel_counts']<=6;ix=W['parallel_indices'][mask];r.ck(not done[ix].any(),'duplicate lane')
    m=W['parallel_maps'][mask];check_affine_maps(m)
    form=W['parallel_forms'][mask];norm=np.take_along_axis(f[ix],m,axis=1)
    A,B,C=((norm.reshape(-1,9,3)@r.IVZ)%3).transpose(2,0,1)
    T=np.empty((len(ix),3,9),dtype=np.int16)
    u=np.empty((len(ix),3),dtype=np.int16);v=u.copy();signs=np.empty((len(ix),2),dtype=np.int16)
    for j,q in enumerate(qb.FORM_KEYS):
        sel=form==j
        if not sel.any():continue
        a,b,c,d,e,g=qb.FORMS[q];mat=np.array([[a,b],[c,d]],dtype=np.int16)
        uu,vv=((np.stack([Z,Z*Z%3],axis=1)@r.invmat(mat))*np.array([e,g])[None,:]%3).T
        bp=(a*B[sel]+b*C[sel])%3;cp=(c*B[sel]+d*C[sel])%3
        ap=(A[sel]+e*bp*bp+g*cp*cp)%3
        T[sel]=np.stack([ap,bp,cp],axis=1);u[sel]=uu;v[sel]=vv;signs[sel]=[e,g]
    values,b2,sq2=replay_bank(T,counts[ix],3,cost,witness,reachable)
    a,b,c=values.transpose(1,0,2);e,g=signs.T
    # Actual z² gate and affine unary read-outs.
    UB=np.stack([np.ones(3,dtype=np.int16),Z,Z*Z%3]);IB=r.invmat(UB)
    uu=(u@IB%3)@UB%3;vv=(v@IB%3)@UB%3
    u2=((u*u%3)@IB%3)@UB%3;v2=((v*v%3)@IB%3)@UB%3
    S1=(uu[:,None,:]+b[:,:,None])**2%3;S2=(vv[:,None,:]+c[:,:,None])**2%3
    out=(a[:,:,None]+e[:,None,None]*(u2[:,None,:]-S1)+g[:,None,None]*(v2[:,None,:]-S2))%3
    r.ck(np.array_equal(out.reshape(-1,27),norm),'parallel output')
    done[ix]=True;print('direct parallel circuits',len(ix),'banks',b2,flush=True);parallel_count=len(ix)
    # Actual non-affine triple-fold witness.
    ntri=0
    for i,q in zip(result['arbitrary_triple_input_indices'],result['arbitrary_triple_witnesses']):
        if q is None:continue
        r.ck(not done[i],'duplicate triple')
        m=np.array(q['coordinate_new_to_old'],dtype=np.int16);check_affine_maps(m[None,:])
        r.ck(len(q['square_inputs'])+3==q['count']==counts[i],'triple count')
        a,u,v,B=s.verify_subspace_program(q['square_inputs'],q['slice_readouts'])
        S=(Z+B[:,None])**2%3;g,e,w=q['g'],q['e'],q['w']
        got=(g*(a[:,None]+(Z+u[:,None]+S)**2+(-Z+v[:,None]+S)**2)+e*S+w*Z)%3
        r.ck(np.array_equal(got.reshape(27),f[i,m]),'triple output')
        done[i]=True;ntri+=1
    r.ck(done.all(),'every orbit replayed')
    r.ck(int(counts.max())<=6,'six upper bound')
    data=dict(result='PASS',representative_circuits=n,replayed_truth_entries=n*27,two_fold_circuits=two_count,parallel_fold_circuits=parallel_count,nonaffine_triple_fold_circuits=ntri,
              two_distinct_banks=banks,parallel_distinct_banks=b2,actual_bank_square_checks=sq+sq2,maximum_squares=int(counts.max()),
              weighted_functions=int(F['orbit_weights'].sum(dtype=np.int64))*81,seconds=round(time.perf_counter()-st,3))
    print(data,flush=True);open('r3_six_replay.json','w').write(json.dumps(data,indent=2))
if __name__=='__main__':main()

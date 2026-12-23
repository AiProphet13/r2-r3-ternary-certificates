"""Exact chained-fold searches in the free-affine GF(3) square-gate model."""
import argparse,itertools,json,time
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb

PATS=[np.array(list(itertools.product(range(3),repeat=m)),dtype=np.int16).reshape(3**m,m) for m in range(10)]
AFF=s.AT
Z=np.arange(3,dtype=np.int16)
def scalar_checks():
    n=0
    for A,bf,cf,B,g,e,a,lam,k in itertools.product(range(3),range(3),range(3),range(3),(1,2),range(3),(1,2),(1,2),range(3)):
        if (bf-k-cf*(a*lam-B))%3:continue
        C=(a*B-lam-lam*g*(cf-e))%3;ap=(A-e*B*B-g*(C+lam*B*B)**2)%3;w=(k+a*lam*e)%3
        rr=(a*lam-B)%3
        # Gauge-normalized absorbed first slice differs by an affine
        # combination of 1, rr, cf. Check the stronger symbolic expression.
        base=(A-g*cf*cf-cf*rr*rr)%3
        expected=(base-e*(1+(a*lam)*rr)+(-g*e*e)-2*e*(1-g*cf)-cf)%3
        # Direct reduced expansion includes the constant -g from base square.
        expected=(expected-g)%3
        r.ck(ap==expected,'gauge simplification')
        for z in range(3):
            s1=(z+B)**2%3;t=(a*z+C+lam*s1)**2%3
            r.ck((ap+w*z+e*s1+g*t-A-bf*z-cf*z*z)%3==0,'chain identity')
            n+=1
    m=0
    for A,bf,cf,B,z in itertools.product(range(3),repeat=5):
        c1=(-1+cf+bf+B*(1+cf))%3;c2=(-1+cf-bf-B*(1+cf))%3
        ap=(A+(cf-1+B*B)**2+(B*(1+cf)+bf)**2)%3;s1=(z+B)**2%3
        r.ck((ap+(z+c1+s1)**2+(-z+c2+s1)**2-A-bf*z-cf*z*z)%3==0,'triple identity');m+=1
    return {'two_fold_scalar_entries':n,'triple_fold_scalar_entries':m}

def two(lut,f,target=0,verbose=False):
    """Exact minimum WITHIN two-fold family over 13 projective directions.
    target>0 permits early exit at target.  All a,lambda,e gauges collapse.
    For zero fiber C, unconstrained R is enumerated.  Coordinate shifts
    z->z+h(x,y) with affine h do not change the slice quotient cost."""
    n=len(f);best=np.full(n,99,dtype=np.uint8);maps=np.full(n,-1,dtype=np.int8)
    gs=np.zeros(n,dtype=np.int8);ks=gs.copy();rs=np.zeros((n,9),dtype=np.int8)
    valid_dir=np.zeros(n,dtype=np.int8)
    for ci,chart in enumerate(r.CHARTS):
        live=np.flatnonzero(best>target) if target else np.arange(n)
        if not len(live):break
        A,bf,cf=((f[live][:,chart].reshape(-1,9,3)@r.IVZ)%3).transpose(2,0,1)
        zero=cf==0
        masks=zero@2**np.arange(9)
        valid_dir[live]+=np.any(np.stack([np.all(~zero|(bf==k),axis=1) for k in range(3)]),axis=0)
        cpt=qb.qpt(cf)
        for k in range(3):
            valid=np.flatnonzero(np.all(~zero|(bf==k),axis=1))
            if not len(valid):continue
            # rr=(bf-k)/cf on support; free on zeros.
            rr=((bf[valid]-k)*cf[valid])%3
            # Atilde quotient = A - g cf² - cf rr² mod span(1,rr,cf)
            common=(A[valid]-cf[valid]*rr*rr)%3
            c2=cf[valid]*cf[valid]%3
            km=masks[valid]
            ap=[qb.qpt((common-g*c2)%3) for g in (1,2)]
            for mask in np.unique(km):
                loc=np.flatnonzero(km==mask)
                zp=np.flatnonzero((int(mask)>>np.arange(9))&1);pat=PATS[len(zp)]
                # Chunk to bound memory.
                chunk=max(1,300000//len(pat))
                for st in range(0,len(loc),chunk):
                    q=loc[st:st+chunk]
                    rows=np.broadcast_to(rr[q,None,:],(len(q),len(pat),9)).copy()
                    rows[:,:,zp]=pat[None,:,:]
                    ps=qb.qpt(rows)
                    c=cpt[valid[q],None]
                    for gi,g in enumerate((1,2)):
                        vs=lut[ap[gi][q,None],ps,c]+2
                        mins=vs.argmin(axis=1);v=vs[np.arange(len(q)),mins]
                        dst=live[valid[q]];ok=v<best[dst];ii=dst[ok]
                        best[ii]=v[ok];maps[ii]=ci;gs[ii]=g;ks[ii]=k
                        rs[ii]=rows[np.arange(len(q)),mins][ok]
        if verbose:print('two-fold direction',ci+1,r.hist(best),flush=True)
    return best,maps,gs,ks,rs,valid_dir

def recover_two(A,bf,cf,rr,g,k):
    B=(1-rr)%3;C=(B-1-g*cf)%3;ap=(A-g*(C+B*B)**2)%3
    return ap,B,C

def verify_two(f,result,lut,cost,witness,reachable,save_all=False):
    best,maps,gs,ks,rs,_=result;ids=np.flatnonzero(maps>=0)
    charts=r.CHARTS[maps[ids]];norm=np.take_along_axis(f[ids],charts,axis=1)
    A,bf,cf=((norm.reshape(-1,9,3)@r.IVZ)%3).transpose(2,0,1)
    rr=rs[ids].astype(np.int16);g=gs[ids,None];k=ks[ids,None]
    ap,B,C=recover_two(A,bf,cf,rr,g,k)
    r.ck(np.array_equal(lut[qb.qpt(ap),qb.qpt(B),qb.qpt(C)]+2,best[ids]),'two-fold subspace cost')
    S1=(Z+B[:,:,None])**2%3;S2=(Z+C[:,:,None]+S1)**2%3
    out=(ap[:,:,None]+k[:,:,None]*Z+g[:,:,None]*S2)%3
    r.ck(np.array_equal(out.reshape(-1,27),norm),'two-fold replay')
    ex=[]
    sel=range(len(ids)) if save_all else range(min(30,len(ids)))
    for i in sel:
        prog,read=s.compile_three(ap[i],B[i],C[i],cost,witness,reachable)
        r.ck(len(prog)+2==best[ids[i]],'two-fold circuit cost')
        vals=s.verify_subspace_program(prog,read)
        r.ck(np.array_equal(vals,np.array([ap[i],B[i],C[i]])),'explicit bivariate program')
        a,b,c=vals;S=(Z+b[:,None])**2%3
        v=(a[:,None]+int(k[i,0])*Z+int(g[i,0])*(Z+c[:,None]+S)**2)%3
        r.ck(np.array_equal(v.reshape(27),norm[i]),'explicit circuit replay')
        ex.append(dict(index=int(ids[i]),count=int(best[ids[i]]),coordinate_new_to_old=charts[i].tolist(),square_inputs=prog,slice_readouts=read,g=int(g[i,0]),k=int(k[i,0]),truth_table=f[ids[i]].tolist()))
    return {'replayed_truth_entries':len(ids)*27,'explicit_circuits':len(ex),'examples':ex}

def triple(lut,f,target=6,all_shifts=False):
    """3 folds, affine B gauge, e,g,w wrapper. Chart shifts optional."""
    n=len(f);best=np.full(n,99,dtype=np.uint8);recs=[None]*n
    for ci,chart in enumerate(r.CHARTS):
        live=np.flatnonzero(best>target)
        if not len(live):break
        A0,b0,c0=((f[live][:,chart].reshape(-1,9,3)@r.IVZ)%3).transpose(2,0,1)
        for h in (r.SHIFT2 if all_shifts else r.SHIFT2[:1]):
            ix=np.flatnonzero(best[live]>target)
            if not len(ix):break
            A=(A0[ix]+h*b0[ix]+h*h*c0[ix])%3;b=(b0[ix]-h*c0[ix])%3;c=c0[ix]
            for e,g,w in itertools.product(range(3),(1,2),range(3)):
                B=AFF[None,:,:]
                aa=g*(A[:,None,:]-e*B*B)%3
                bf=g*(b[:,None,:]+e*B-w)%3
                cf=g*(c[:,None,:]-e)%3
                D=(bf+B*(1+cf))%3;K=(cf-1+B*B)%3
                c1=(cf-1+D)%3;c2=(cf-1-D)%3
                ap=(aa+K*K+D*D)%3
                v=lut[qb.qpt(ap),qb.qpt(c1),qb.qpt(c2)]+3
                j=v.argmin(1);vv=v[np.arange(len(ix)),j]
                idx=live[ix];ok=vv<best[idx]
                for t in np.flatnonzero(ok):
                    i=idx[t];u=j[t];local=(np.arange(9)[:,None]*3+(Z[None,:]+h[:,None])%3).reshape(-1)
                    recs[i]=(chart[local],ap[t,u],c1[t,u],c2[t,u],AFF[u],e,g,w)
                best[idx[ok]]=vv[ok]
    return best,recs

def verify_triple(f,result,cost,witness,reachable):
    best,recs=result;examples=[]
    for i,rec in enumerate(recs):
        if rec is None:continue
        chart,ap,c1,c2,B,e,g,w=rec
        prog,read=s.compile_three(ap,c1,c2,cost,witness,reachable)
        r.ck(len(prog)+3==best[i],'triple cost')
        a,u,v=s.verify_subspace_program(prog,read)
        S=(Z+B[:,None])**2%3
        result=(g*(a[:,None]+(Z+u[:,None]+S)**2+(-Z+v[:,None]+S)**2)+e*S+w*Z)%3
        r.ck(np.array_equal(result.reshape(27),f[i,chart]),'triple replay')
        examples.append(dict(index=i,count=int(best[i]),coordinate_new_to_old=chart.tolist(),square_inputs=prog,slice_readouts=read,B=B.tolist(),e=e,g=g,w=w,truth_table=f[i].tolist()))
    return examples

def main():
    p=argparse.ArgumentParser();p.add_argument('--sample',type=int,default=100000);p.add_argument('--out',default='chained_fold_audit.json');args=p.parse_args();st=time.perf_counter()
    scalar=scalar_checks();print(scalar,flush=True)
    layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    old=json.load(open('six_threshold.json'));fr=np.array([x['truth_table'] for x in old['residual_examples']],dtype=np.int16)
    result=two(lut,fr,verbose=True);vr=verify_two(fr,result,lut,cost,witness,reachable,True)
    hard=np.flatnonzero(result[0]>6)
    print('residual two-fold',r.hist(result[0]),flush=True)
    if len(hard):
        tr=triple(lut,fr[hard],all_shifts=True);vt=verify_triple(fr[hard],tr,cost,witness,reachable)
        print('residual triple-fold',r.hist(tr[0]),flush=True)
    else:tr=(np.array([],dtype=np.uint8),[]);vt=[]
    merged=result[0].copy();merged[hard]=np.minimum(merged[hard],tr[0])
    data=dict(scalar_checks=scalar,residual_two_hist=r.hist(result[0]),residual_triple_hist=r.hist(tr[0]),residual_merged_hist=r.hist(merged),residual_two_witnesses=vr,residual_triple_indices=hard.tolist(),residual_triple_witnesses=vt)
    if args.sample:
        rng=np.random.default_rng(20261219);rng.integers(0,3,(59049,27),dtype=np.int16)
        f=r.truth(rng.integers(0,3,(args.sample,27),dtype=np.int16))
        rr=two(lut,f,verbose=True);v=verify_two(f,rr,lut,cost,witness,reachable)
        deg6=r.coeff(f)[:,r.TOP]!=0
        data.update(sample_count=len(f),sample_two_fold_hist=r.hist(rr[0]),sample_degree6_hist=r.hist(rr[0][deg6]),eligible_direction_hist=r.hist(rr[-1]),sample_two_witnesses=v)
        np.savez_compressed('chained_sample.npz',counts=rr[0],charts=rr[1],g=rr[2],k=rr[3],rr=rr[4],eligible=rr[5])
    data['seconds']=round(time.perf_counter()-st,3);open(args.out,'w').write(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if 'witness' not in k},flush=True)
if __name__=='__main__':main()

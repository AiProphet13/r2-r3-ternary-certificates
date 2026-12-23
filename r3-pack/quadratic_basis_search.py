"""General nondegenerate coupling quadratic in the shared-slice architecture.
f=A+zB+z²C; choose any independent pair B',C' and signed two-product folds.
All unary factor squares lie in span{1,z,z²}. Further free basis choice does
not cost square gates. Does not assert unrestricted R(3) optimum.
"""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
import slice_space_search as s
import prime_atta_r3 as r

FORMS={}
for a,b,c,d in itertools.product(range(3),repeat=4):
    if (a*d-b*c)%3==0:continue
    for e,f in itertools.product((1,2),repeat=2):
        q=((e*a*a+f*c*c)%3,(2*(e*a*b+f*c*d))%3,(e*b*b+f*d*d)%3)
        FORMS.setdefault(q,(a,b,c,d,e,f))
r.ck(len(FORMS)==18,'nondegenerate form census')
FORM_KEYS=list(FORMS)
def qpoint_table():
    t=np.array(list(itertools.product(range(3),repeat=9)),dtype=np.int16)
    return s.quotpoints(t)
QPT=qpoint_table()
def qpt(f):return QPT[r.code2(f)]
def choose(lut,A,B,C):
    bp=qpt(B);cp=qpt(C)
    B2=B*B%3;BC=B*C%3;C2=C*C%3
    best=np.full(len(A),99,dtype=np.uint8);which=np.full(len(A),-1,dtype=np.int8)
    for i,(a,b,c) in enumerate(FORM_KEYS):
        ap=qpt((A+a*B2+b*BC+c*C2)%3)
        v=lut[ap,bp,cp]+3
        ok=v<best;best[ok]=v[ok];which[ok]=i
    return best,which
def all_chart(lut,f):
    n=len(f);best=np.full(n,99,dtype=np.uint8);maps=np.tile(np.arange(27,dtype=np.int16),(n,1));form=np.full(n,-1,dtype=np.int8)
    for chart in r.CHARTS:
        live=np.flatnonzero(best>3)
        if not len(live):break
        t=(f[live][:,chart].reshape(-1,9,3)@r.IVZ)%3;A,B,C=t.transpose(2,0,1)
        for h in r.SHIFT2:
            sub=np.flatnonzero(best[live]>3)
            if not len(sub):break
            ix=live[sub];c=C[sub];b0=B[sub];a0=A[sub]
            b=(b0-h*c)%3;a=(a0+h*b0+h*h*c)%3
            v,which=choose(lut,a,b,c)
            ok=v<best[ix];ind=ix[ok];best[ind]=v[ok];form[ind]=which[ok]
            local=(np.arange(9)[:,None]*3+(np.arange(3)[None,:]+h[:,None])%3).reshape(-1)
            maps[ind]=chart[local]
    return best,maps,form
def verify(lut,f,best,maps,form,cost,witness,reachable,save_examples=30):
    norm=np.take_along_axis(f,maps,axis=1)
    t=(norm.reshape(-1,9,3)@r.IVZ)%3
    A,B,C=t.transpose(2,0,1);examples=[]
    rec=np.empty_like(norm);z=np.arange(3,dtype=np.int16);z2=z*z%3
    for j,q in enumerate(FORM_KEYS):
        m=form==j
        if not m.any():continue
        a,b,c,d,e,g=FORMS[q]
        mat=np.array([[a,b],[c,d]],dtype=np.int16);iv=r.invmat(mat)
        u,v=((np.stack([z,z2],axis=1)@iv)*np.array([e,g])[None,:]%3).T
        Bp=(a*B[m]+b*C[m])%3;Cp=(c*B[m]+d*C[m])%3
        Ap=(A[m]+e*Bp*Bp+g*Cp*Cp)%3
        ct=lut[qpt(Ap),qpt(Bp),qpt(Cp)]+3
        r.ck(np.array_equal(ct,best[m]),'wrong cost')
        rec[m]=((Ap[:,:,None]+e*u*u+g*v*v-e*(Bp[:,:,None]+u)**2-g*(Cp[:,:,None]+v)**2)%3).reshape(-1,27)
        # Explicit square circuit for the most expensive examples.
        candidates=np.flatnonzero(m&(best==best.max()))[:save_examples]
        for i in candidates:
            if len(examples)>=save_examples:break
            ap=(A[i]+e*((a*B[i]+b*C[i])%3)**2+g*((c*B[i]+d*C[i])%3)**2)%3
            bp=(a*B[i]+b*C[i])%3;cp=(c*B[i]+d*C[i])%3
            prog,read=s.compile_three(ap,bp,cp,cost,witness,reachable)
            r.ck(len(prog)+3==best[i],'program count')
            r.ck(np.array_equal(s.verify_subspace_program(prog,read),np.array([ap,bp,cp])),'program')
            examples.append(dict(index=int(i),count=int(best[i]),coefficients=r.coeff(f[i:i+1])[0].tolist(),coordinate_new_to_old=maps[i].tolist(),
               coupling_form=list(q),change_of_basis=[a,b,c,d,e,g],square_inputs=prog,slice_readouts=read,
               coupling_unary_u=u.tolist(),coupling_unary_v=v.tolist()))
    out=np.empty_like(rec);np.put_along_axis(out,maps,rec,axis=1)
    r.ck(np.array_equal(out,f),'general basis fold')
    return examples
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='r3_quadratic_results');p.add_argument('--search',type=int,default=100000);p.add_argument('--seed',type=int,default=20261219)
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);start=time.perf_counter()
    layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    rng=np.random.default_rng(a.seed);rng.integers(0,3,(59049,27),dtype=np.int16)
    f=r.truth(rng.integers(0,3,(a.search,27),dtype=np.int16))
    t=(f.reshape(-1,9,3)@r.IVZ)%3;A,B,C=t.transpose(2,0,1)
    best,form=choose(lut,A,B,C);print('quadratic form fixed chart',r.hist(best),flush=True)
    results=dict(result='PASS',nondegenerate_forms=18,fixed_sample=r.hist(best))
    # Full 351*18 search only on seven/eight candidates to find six or below;
    # other words already meet the user's 7-barrier. For exact family hist,
    # use all charts on all inputs when requested (can be slow).
    m=best>=7;ff=f[m];subbest,maps,form=all_chart(lut,ff)
    examples=verify(lut,ff,subbest,maps,form,cost,witness,reachable)
    merged=best.copy();merged[m]=subbest
    results.update(count=len(f),searched_subset=len(ff),sample_upper_bounds=r.hist(merged),searched_subset_exact_hist=r.hist(subbest),residual_examples=examples)
    print('enhanced sample upper bounds',r.hist(merged),flush=True)
    results['seconds']=round(time.perf_counter()-start,3)
    (out/'audit_basis.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()

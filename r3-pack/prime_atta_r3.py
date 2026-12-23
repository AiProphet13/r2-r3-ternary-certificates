"""PRIME–ATTA R(3): exact high-coefficient normalization and fold compiler.
Python 3.10+, NumPy. GF(3) residue order 0,1,2. Affine operations are free;
only square gates count. This does not model routing, electrical area or time.
"""
import argparse,itertools,json,time,math
from collections import Counter
from pathlib import Path
import numpy as np

Q=3**9
N=3**27
X3=np.array(list(itertools.product(range(3),repeat=3)),dtype=np.int16)
EX3=X3.copy()
X2=np.array(list(itertools.product(range(3),repeat=2)),dtype=np.int16)
EX2=X2.copy()
X,Y=X2.T
LIN2=np.array([np.ones(9,dtype=np.int16),X,Y])
DIRS=[X,Y,(X+Y)%3,(X-Y)%3]
PAIRS=list(itertools.combinations(range(4),2))
POW2=3**np.arange(8,-1,-1,dtype=np.int64)
POW3=3**np.arange(26,-1,-1,dtype=np.int64)
DEG=EX3.sum(axis=1)
HIGH=np.flatnonzero(DEG>=4)
LOW=np.flatnonzero(DEG<4)
def ix(i,j,k):return i*9+j*3+k
TOP=ix(2,2,2)
D5=[ix(1,2,2),ix(2,1,2),ix(2,2,1)]
PURE=[ix(2,2,0),ix(2,0,2),ix(0,2,2)]
MIX=[ix(1,2,1),ix(2,1,1),ix(1,1,2)]
BADB=[ix(1,2,1),ix(2,1,1),ix(2,2,1)]
BADC=[ix(1,2,2),ix(2,1,2),ix(2,2,2)]
V3=np.prod(X3[None,:,:]**EX3[:,None,:],axis=2)%3
V2=np.prod(X2[None,:,:]**EX2[:,None,:],axis=2)%3
VZ=np.array([[z**i%3 for z in range(3)] for i in range(3)],dtype=np.int16)
def ck(ok,msg):
    if not bool(ok):raise AssertionError(msg)
def invmat(a):
    a=np.concatenate([a.copy(),np.eye(len(a),dtype=np.int16)],axis=1)%3
    n=len(a)
    for j in range(n):
        p=j+np.flatnonzero(a[j:,j])[0]
        a[[j,p]]=a[[p,j]]
        a[j]=(a[j]*a[j,j])%3
        for i in range(n):
            if i!=j:a[i]=(a[i]-a[i,j]*a[j])%3
    ck(np.array_equal(a[:,:n],np.eye(n,dtype=np.int16)),'invert')
    return a[:,n:]
IV3=invmat(V3);IV2=invmat(V2);IVZ=invmat(VZ)
def truth(c):return (np.asarray(c,dtype=np.int16)@V3)%3
def coeff(f):return (np.asarray(f,dtype=np.int16)@IV3)%3
def code2(a):return np.asarray(a,dtype=np.int16)@POW2
def basis_values(dirs):
    return np.vstack((LIN2,*[(DIRS[i]**2)%3 for i in dirs])).astype(np.int16)
def perm(A=None,b=None):
    A=np.eye(3,dtype=np.int16) if A is None else np.asarray(A,dtype=np.int16)
    b=np.zeros(3,dtype=np.int16) if b is None else np.asarray(b,dtype=np.int16)
    p=((X3@A.T+b)%3)@np.array([9,3,1],dtype=np.int16)
    ck(len(set(p.tolist()))==27,'noninvertible coordinate map')
    return p.astype(np.int16)
def swap(i,j):
    A=np.eye(3,dtype=np.int16);A[[i,j]]=A[[j,i]];return perm(A)
def shear_xy(a,b):
    A=np.eye(3,dtype=np.int16);A[0,2]=a;A[1,2]=b;return perm(A)
def shear_zx():
    A=np.eye(3,dtype=np.int16);A[2,0]=1;return perm(A)
SXZ,SYZ,SXY=swap(0,2),swap(1,2),swap(0,1)
SHZ=shear_zx()
SHXY={(a,b):shear_xy(a,b) for a,b in itertools.product(range(3),repeat=2)}
TR={v:perm(b=v) for v in itertools.product(range(3),repeat=3)}

def normalize(f):
    """Proposed AGL(3,3) normalizer, with explicit maps new -> original."""
    f=np.asarray(f,dtype=np.int16).copy()
    n=len(f);maps=np.tile(np.arange(27,dtype=np.int16),(n,1))
    c=coeff(f)
    case1=c[:,TOP]==0
    case2=~case1
    stats=Counter()
    def apply(mask,p):
        if not np.any(mask):return
        f[mask]=f[mask][:,p];maps[mask]=maps[mask][:,p]
        c[mask]=coeff(f[mask])
    m=case1&(c[:,D5[2]]==0)&(c[:,D5[0]]!=0);apply(m,SXZ)
    m=case1&(c[:,D5[2]]==0)&(c[:,D5[1]]!=0);apply(m,SYZ)
    ck(np.all(np.any(c[case1][:,D5],axis=1)==(c[case1,D5[2]]!=0)),'degree5 pivot')
    piv=case1&(c[:,D5[2]]!=0)
    stats['case1_pivots']=int(piv.sum())
    a=c[:,D5[0]]*c[:,D5[2]]%3;b=c[:,D5[1]]*c[:,D5[2]]%3
    for i,j in SHXY:apply(piv&(a==i)&(b==j),SHXY[i,j])
    ck(not np.any(c[case1][:,BADC]),'case1 C not quadratic')
    # Nonzero top coefficient is its own inverse over GF(3).
    shifts=c[:,D5]*c[:,TOP,None]%3
    for t in TR:apply(case2&np.all(shifts==t,axis=1),TR[t])
    ck(not np.any(c[case2][:,D5]),'case2 centering')
    bad=case2&np.all((c[:,PURE]+c[:,TOP,None])%3==0,axis=1)
    stats['centered_bad_slice']=int(bad.sum())
    already=bad&(c[:,MIX[0]]==0)&(c[:,MIX[1]]==0)
    stats['centered_bad_already_quadratic_B']=int(already.sum())
    esc=bad&~already
    m=esc&(c[:,MIX[0]]==0);apply(m,SXY)
    ck(np.all(c[esc,MIX[0]]!=0),'bad-slice pivot')
    apply(esc,SHZ)
    ck(not np.any(c[case2][:,D5]),'escape revived degree5')
    stats['centered_bad_escape_shear']=int(esc.sum())
    # Move any nonzero D into xy. Rows with already-quadratic B need no move;
    # all remaining rows have at least one nonzero D.
    active=case2&~already
    m=active&((c[:,PURE[0]]+c[:,TOP])%3==0)&((c[:,PURE[1]]+c[:,TOP])%3!=0);apply(m,SYZ)
    m=active&((c[:,PURE[0]]+c[:,TOP])%3==0)&((c[:,PURE[2]]+c[:,TOP])%3!=0);apply(m,SXZ)
    D=(c[:,PURE[0]]+c[:,TOP])%3
    ck(np.all(D[active]!=0),'case2 D pivot')
    a=c[:,MIX[0]]*D%3;b=c[:,MIX[1]]*D%3
    for i,j in SHXY:apply(active&(a==i)&(b==j),SHXY[i,j])
    ck(not np.any(c[case2][:,BADB]),'case2 B not quadratic')
    ck(not np.any(c[case2][:,D5]),'final degree5')
    # Each composed mapping must be an affine permutation and preserve truth.
    b=X3[maps[:,0]]
    A=np.stack([X3[maps[:,i]]-b for i in (9,3,1)],axis=2)%3
    rebuilt=((np.einsum('pd,ndk->npk',X3,A.transpose(0,2,1))+b[:,None,:])%3)@np.array([9,3,1])
    ck(np.array_equal(rebuilt,maps),'composition is not affine')
    stats['case1']=int(case1.sum());stats['case2']=int(case2.sum())
    return f,maps,c,dict(stats)

def slices(f):
    """A,B,C truth on x,y and exact absorbed intercept A+B²+C²."""
    t=(np.asarray(f,dtype=np.int16).reshape(-1,9,3)@IVZ)%3
    a,b,c=t.transpose(2,0,1)
    return (a+b*b+c*c)%3,b,c

def bank_plan(dirs):
    B=basis_values(dirs)
    d=len(B);coeffs=np.array(list(itertools.product(range(3),repeat=d)),dtype=np.int8)
    vals=(coeffs.astype(np.int16)@B)%3
    raw=code2(vals);cost=np.full(Q,99,dtype=np.int8)
    outer=np.zeros((Q,d),dtype=np.int8);inner=outer.copy();weight=np.zeros(Q,dtype=np.int8)
    cost[raw]=0;outer[raw]=coeffs
    for j,u in enumerate(vals):
        sq=u*u%3
        for s in (1,2):
            raw=code2((vals+s*sq)%3)
            ok=cost[raw]>1;ind=raw[ok]
            cost[ind]=1;outer[ind]=coeffs[ok];inner[ind]=coeffs[j];weight[ind]=s
    # Verify all persisted table entries exactly.
    codes=np.flatnonzero(cost<99)
    z=(outer[codes].astype(np.int16)@B+weight[codes,None]*(inner[codes].astype(np.int16)@B)**2)%3
    ck(np.array_equal(code2(z),codes),'bank witness')
    return dict(dirs=dirs,B=B,cost=cost,outer=outer,inner=inner,weight=weight)
def plans():
    p=[bank_plan(q) for q in PAIRS]+[bank_plan((0,1,2))]
    ck(all(np.count_nonzero(q['cost']<99)==8019 and np.count_nonzero(q['cost']==0)==243 for q in p[:6]),'pair coverage')
    ck(np.count_nonzero(p[-1]['cost']<99)==Q and np.count_nonzero(p[-1]['cost']==0)==729,'three-square basis coverage')
    return p
def costs(p,a,b,c):
    raw=np.stack([code2(v) for v in (a,b,c)],axis=1)
    tbl=np.stack([q['cost'] for q in p],axis=1).astype(np.int16)
    cc=tbl[raw].sum(axis=1)+np.array([5]*6+[6],dtype=np.int16)
    idx=np.argmin(cc,axis=1)
    return cc[np.arange(len(raw)),idx],idx,raw
def verify_fold(p,f,original=None,maps=None):
    a,b,c=slices(f);count,which,raw=costs(p,a,b,c)
    # evaluate actual selected bank witnesses, then the two absorption folds.
    recovered=np.zeros_like(f)
    for j,q in enumerate(p):
        mask=which==j
        if not np.any(mask):continue
        code=raw[mask];B=q['B']
        # Explicitly evaluate each optional square following the fixed bank.
        vals=(q['outer'][code].astype(np.int16)@B+q['weight'][code][...,None]*(q['inner'][code].astype(np.int16)@B)**2)%3
        ck(np.array_equal(code2(vals),code),'slice recipe')
        A,Bv,Cv=vals.transpose(1,0,2)
        z=np.arange(3,dtype=np.int16)
        recovered[mask]=((A[:,:,None]-z*z-(z+Bv[:,:,None])**2-(z*z+Cv[:,:,None])**2)%3).reshape(-1,27)
    ck(np.array_equal(recovered,f),'absorption expression')
    if original is not None:
        out=np.empty_like(f);np.put_along_axis(out,maps,recovered,axis=1)
        ck(np.array_equal(out,original),'original coordinates')
    return count,which,raw
def hist(a):return {int(k):int(v) for k,v in zip(*np.unique(a,return_counts=True))}
def fixed_split_exact(p):
    """Exact counts for the specified shared-bank absorption compiler with fixed chart.
    Atilde,B,C independent (translation of A at each B,C)."""
    sig=np.stack([q['cost'] for q in p],axis=1).astype(np.int16)
    groups,counts=np.unique(sig,axis=0,return_counts=True)
    counts=counts.astype(np.int64); h=Counter()
    base=np.array([5]*6+[6],dtype=np.int16)
    for i in range(len(groups)):
        for j in range(len(groups)):
            c=np.min(groups+groups[i]+groups[j]+base,axis=1)
            weights=counts*counts[i]*counts[j]
            for k in np.unique(c):h[int(k)]+=int(weights[c==k].sum())
    ck(sum(h.values())==N,'exact fixed split count')
    return dict(signature_classes=len(groups),counts=dict(sorted(h.items())),fractions={k:v/N for k,v in sorted(h.items())})
def projective_directions3():
    return [v for v in itertools.product(range(3),repeat=3) if any(v) and next(i for i in v if i)!=2]

def direction_charts():
    """One linear chart for each z-direction. All affine charts modulo
    in-plane affine reparametrization and z reversal are obtained by z shifts."""
    ds=projective_directions3();ck(len(ds)==13,'directions')
    result=[]
    for z in ds:
        chosen=None
        for x,y in itertools.product(ds,repeat=2):
            A=np.column_stack([x,y,z])
            if round(np.linalg.det(A))%3!=0:
                chosen=perm(A);break
        ck(chosen is not None,'chart')
        result.append(chosen)
    return np.array(result,dtype=np.int16)
SHIFT2=np.array([(a+b*X+c*Y)%3 for a,b,c in itertools.product(range(3),repeat=3)],dtype=np.int16)
CHARTS=direction_charts()
def search_affine(p,f,initial=None):
    """351-chart quotient search. Exact minimum in the shared-bank absorption
    family over all affine charts (GL2 and z scaling do not change its cost)."""
    n=len(f);best=np.full(n,99,dtype=np.int16)
    maps=np.tile(np.arange(27,dtype=np.int16),(n,1))
    bank=np.full(n,-1,dtype=np.int8)
    if initial is not None:best[:]=initial
    # Always retain an explicit minimizing witness. Initial is intended only
    # as comparison, not used to skip equal-cost chart witnesses.
    best[:]=99
    tbl=np.stack([q['cost'] for q in p],axis=1).astype(np.int16)
    add=np.array([5]*6+[6],dtype=np.int16)
    for chart in CHARTS:
        # 5 is the absolute lowest cost in this family.
        live=np.flatnonzero(best>5)
        if not len(live):break
        t=(f[live][:,chart].reshape(-1,9,3)@IVZ)%3
        A,B,C=t.transpose(2,0,1)
        Ccost=tbl[code2(C)]
        for h in SHIFT2:
            sub=np.flatnonzero(best[live]>5)
            if not len(sub):break
            ix0=live[sub];c=C[sub];b0=B[sub];a0=A[sub]
            b=(b0-h*c)%3
            a=(a0+h*b0+h*h*c+b*b+c*c)%3
            cc=tbl[code2(a)]+tbl[code2(b)]+Ccost[sub]+add
            ix1=np.argmin(cc,axis=1);v=cc[np.arange(len(ix1)),ix1]
            ok=v<best[ix0]
            ind=ix0[ok];best[ind]=v[ok];bank[ind]=ix1[ok]
            local=(np.arange(9)[:,None]*3+(np.arange(3)[None,:]+h[:,None])%3).reshape(-1)
            maps[ind]=chart[local]
    norm=np.take_along_axis(f,maps,axis=1)
    vc,which,raw=verify_fold(p,norm,f,maps)
    ck(np.array_equal(vc,best),'best chart witness')
    return best,maps,bank
def theorem_checks():
    # Independently verify Shamar grid and Grover indicator; degree tests
    # below are exhaustive over the coefficient-level high-degree signatures.
    x,y=X2.T;s=(x+y)**2%3;sh=(x+y+(x+s)**2)%3
    # input order -1,0,+1 was original. Reorder original table to 0,1,2.
    original=np.array([[1,-1,1],[0,0,-1],[1,-1,0]])%3
    rx=np.array([1,2,0]);expect=original[np.ix_(rx,rx)].reshape(-1)
    ck(np.array_equal(sh,expect),'Shamar')
    x,y,z=X3.T
    delta=(1-((x*x+y*y)**2+z*z)**2)%3
    ck(np.array_equal(delta,np.all(X3==0,axis=1).astype(int)),'Grover')
    cd=coeff(delta[None,:])[0]
    ck(cd[TOP]!=0,'Grover top term')
    program_count=13*39*119*361*1089*2*3**8
    # Full affine residual has 9 dims incl constant; output using fifth
    # gate nonzero weight leaves 8 free trits, sign 2. Redundant <=4 circuits
    # are bounded separately if counting all <=5.
    return dict(shamar=sh.tolist(),grover=delta.tolist(),grover_top_coeff=int(cd[TOP]),grover_squarers=5,
                fifth_gate_program_count=program_count,base3_log_count=math.log(program_count,3))
def suite(p,out,random_n,bad_n,search_n,seed):
    rng=np.random.default_rng(seed)
    # Exhaust all possible degree>=4 signatures. Lower-degree coefficients
    # cannot affect the normalization decisions under affine substitutions.
    signatures=np.array(list(itertools.product(range(3),repeat=len(HIGH))),dtype=np.int16)
    ck(len(signatures)==59049,'signature count')
    hc=rng.integers(0,3,(len(signatures),27),dtype=np.int16);hc[:,HIGH]=signatures
    fc=truth(hc)
    f,m,c,st=normalize(fc);count,which,raw=verify_fold(p,f,fc,m)
    ck(max(count)<=8,'high signature coverage')
    hs=dict(count=len(fc),normalizer=st,gate_hist=hist(count),verified_truth_entries=len(fc)*27)
    # Uniform independent full functions.
    fc=truth(rng.integers(0,3,(random_n,27),dtype=np.int16))
    f,m,c,st=normalize(fc);count,which,raw=verify_fold(p,f,fc,m)
    ck(max(count)<=8,'random coverage')
    rr=dict(count=random_n,normalizer=st,gate_hist=hist(count),verified_truth_entries=random_n*27)
    # Adversarial centered delta slice plus random translations. All 54
    # centered degree>=4 signatures occur in the exhaustive signature sweep.
    bads=rng.integers(0,3,(bad_n,27),dtype=np.int16)
    bads[:,TOP]=rng.integers(1,3,bad_n,dtype=np.int16)
    bads[:,D5]=0;bads[:,PURE]=-bads[:,TOP,None]%3
    bf=truth(bads);shifts=rng.integers(0,3,(bad_n,3),dtype=np.int16)
    for t in TR:
        mask=np.all(shifts==t,axis=1);bf[mask]=bf[mask][:,TR[t]]
    bnorm,bmaps,bc,bs=normalize(bf);bn,_,_=verify_fold(p,bnorm,bf,bmaps)
    ck(max(bn)<=8,'adversarial coverage')
    br=dict(count=bad_n,normalizer=bs,gate_hist=hist(bn),verified_truth_entries=bad_n*27)
    results=dict(result='PASS',seed=seed,high_signatures=hs,random=rr,bad_slice=br,
                 fixed_split_exact=fixed_split_exact(p),theorems=theorem_checks())
    Path(out,'normalization_audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('normalization',hs,rr,br,flush=True)
    print('fixed split',results['fixed_split_exact'],flush=True)
    if search_n:
        # Full 351-chart quotient on a specified subset of the uniform sample.
        ff=fc[:search_n]
        b,mp,which=search_affine(p,ff)
        ck(max(b)<=8,'all-chart search worse than normalization')
        hard=np.flatnonzero(b>=7)
        # Store enough independent examples and affine maps for later research.
        examples=[]
        for i in hard[:1000]:
            examples.append(dict(index=int(i),count=int(b[i]),coefficients=coeff(ff[i:i+1])[0].tolist(),truth_table=ff[i].tolist(),
                                 new_to_old=mp[i].tolist(),bank=int(which[i])))
        sr=dict(count=len(ff),counts=hist(b),fractions={k:v/len(ff) for k,v in hist(b).items()},chart_count=351,
                warning='exact minimum in tested shared-bank absorption architecture over all affine charts; not an unrestricted squarer lower bound',
                residual_examples=examples)
        results['affine_search']=sr
        print('affine search',sr['counts'],flush=True)
        # Also search designated hard form and centered bad-slice sample.
        nbad=min(bad_n,search_n,10000);bb,_,_=search_affine(p,bf[:nbad])
        results['affine_search_bad_slice']=dict(count=nbad,counts=hist(bb))
        print('affine bad slice',hist(bb),flush=True)
        c0=rng.integers(0,3,(1000,27),dtype=np.int16)
        c0[:,EX3[:,2]!=0]=0
        for idx in (TOP,ix(2,0,1),ix(0,2,1),ix(1,1,2)):c0[:,idx]=1
        hf=truth(c0);bh,mh,wh=search_affine(p,hf)
        results['suggested_hard_family']=dict(count=len(hf),counts=hist(bh),example_coefficients=c0[int(np.argmax(bh))].tolist())
        print('hard family',hist(bh),flush=True)
    Path(out,'audit_r3.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    return results
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='r3_results')
    p.add_argument('--random',type=int,default=100000);p.add_argument('--bad',type=int,default=10000)
    p.add_argument('--search',type=int,default=100000);p.add_argument('--seed',type=int,default=20261219)
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);start=time.perf_counter()
    pp=plans();r=suite(pp,out,a.random,a.bad,a.search,a.seed)
    r['wall_seconds']=round(time.perf_counter()-start,3)
    (out/'audit_r3.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
if __name__=='__main__':main()

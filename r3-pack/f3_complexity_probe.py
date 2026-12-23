"""Exact F3 complexity diagnostic, using the previously certified R(3) atlas.
Residue order 0,1,2 throughout internally. Balanced truth inputs may be signed.
Beam outputs are upper bounds; exact orbit lookup provides minima, if available.
No heuristic failure is ever reported as a lower bound.
"""
from __future__ import annotations
import argparse, csv, itertools, json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import prime_atta_r3 as r
from r3_five_tree import Q, VT, IQ, rref, reduce
from r3_function_lookup import Lookup, P, C as ATLAS, W as WEIGHTS

X=r.X3.astype(np.int16); LIN=X.T; AFF=np.vstack((np.ones(27,np.int16),LIN))
V=r.V3.astype(np.int16); IV=r.IV3.astype(np.int16)
PRJ={n:np.array([q for q in itertools.product(range(3),repeat=n) if any(q) and next(v for v in q if v)==1],np.int16) for n in range(1,4)}
KERNEL=np.array([next(np.array([a,b],np.int16) for a,b in itertools.combinations(PRJ[3],2) if np.dot(a,u)%3==0 and np.dot(b,u)%3==0) for u in PRJ[3]])
assert len(KERNEL)==13 and np.all(np.einsum('lai,li->la',KERNEL,PRJ[3])%3==0)
SHIFT=np.array([((X+h)%3)@np.array([9,3,1]) for h in X],np.int16)
DIR_SHIFT=np.array([((X+h)%3)@np.array([9,3,1]) for h in PRJ[3]],np.int16)
DIR_SHIFT2=np.array([((X+2*h)%3)@np.array([9,3,1]) for h in PRJ[3]],np.int16)

# Explicit exact Gaussian elimination over GF(3), returning coefficients.
def span_readout(vals, pool):
    A=np.asarray(pool,np.int16)%3; b=np.asarray(vals,np.int16)%3
    n,d=A.shape; B=A.copy(); T=np.eye(n,dtype=np.int16); k=0
    for j in range(d):
        ix=np.flatnonzero(B[k:,j]);
        if len(ix)==0:continue
        i=k+int(ix[0]); B[[i,k]]=B[[k,i]];T[[i,k]]=T[[k,i]]
        v=B[k,j];B[k]=B[k]*v%3;T[k]=T[k]*v%3
        for i in range(n):
            if i!=k:
                v=B[i,j]; B[i]=(B[i]-v*B[k])%3;T[i]=(T[i]-v*T[k])%3
        k+=1
        if k==n:break
    w=np.zeros(n,np.int16); rem=b.copy()
    for i in range(k):
        j=int(np.flatnonzero(B[i])[0]); v=rem[j]; rem=(rem-v*B[i])%3;w=(w+v*T[i])%3
    if np.any(rem):return None
    assert np.array_equal(w@A%3,b)
    return w

def in_affine_span_f3(target_vals,pool):return span_readout(target_vals,pool) is not None

def direct_program(target,inputs):
    bank=AFF.copy(); gates=[]
    for M in inputs:
        w=span_readout(M,bank);assert w is not None,'illegal gate input'
        vals=(w@bank%3)**2%3
        gates.append(w.tolist());bank=np.vstack([bank,vals])
    out=span_readout(target,bank);assert out is not None,'illegal output'
    return {'gates':gates,'output':out.tolist()}

def replay(program,target):
    # Independent scalar interpreter (does not use elimination or NumPy).
    for i,(x,y,z) in enumerate(X.tolist()):
        row=[1,x,y,z]
        for w in program['gates']:
            assert len(w)==len(row);row.append((sum(a*b for a,b in zip(w,row))%3)**2%3)
        w=program['output'];assert len(w)==len(row)
        assert sum(a*b for a,b in zip(w,row))%3==int(target[i])%3

# Exact slice rank: same-mode two slices iff flattening rank <=2.
# Cross-mode pair iff contraction along annihilator of one singleton line
# yields a tensor which is one slice in the other mode.
def rank(A):return len(rref(np.asarray(A,np.int16)%3)[0])
def axis_matrix_ranks(vals):
    T=np.asarray(vals,np.int16).reshape(3,3,3)%3
    return tuple(rank(np.moveaxis(T,i,0).reshape(3,9)) for i in range(3))

def exact_slice_rank_3x3x3(vals,axes=None):
    T=np.asarray(vals,np.int16).reshape(3,3,3)%3
    if axes is None:axes=axis_matrix_ranks(T)
    best=min(axes)
    if best<=2:return best
    for i,j in itertools.combinations(range(3),2):
        k=3-i-j;U=T.transpose(i,j,k)
        for K in KERNEL:
            V0=np.einsum('ai,ijk->ajk',K,U)%3
            if rank(V0.transpose(1,0,2).reshape(3,6))<=1:return 2
    return 3

def cp_rank_bounds(vals,axes=None):
    # CP rank = min # of rank-one matrices whose span contains a mode slice space.
    # If flattening rank q is attained, that space itself has a rank-one basis.
    T=np.asarray(vals,np.int16).reshape(3,3,3)%3
    if axes is None:axes=axis_matrix_ranks(T)
    lower=max(axes);upper=9
    if lower==0:return 0,0
    for m,q in enumerate(axes):
        B=rref(np.moveaxis(T,m,0).reshape(3,9))[0].astype(np.int16)
        D=PRJ[q];M=D@B%3;mr=np.array([rank(v.reshape(3,3)) for v in M])
        if q==max(axes) and rank(D[mr==1])<q:lower=max(lower,q+1)
        # Greedy minimum-weight basis of this vector matroid.
        basis=[];s=0
        for i in np.argsort(mr,kind='stable'):
            if rank(np.array(basis+[D[i].tolist()]))>len(basis):basis.append(D[i].tolist());s+=int(mr[i])
            if len(basis)==q:break
        upper=min(upper,s)
    assert lower<=upper
    return int(lower),int(upper)

# Basis-invariant lower bounds: linear radical K(f), and last-square obstruction.
def nonlinearity_dimension(vals):
    f=np.asarray(vals,np.int16)%3
    delta=(f[SHIFT]-f)%3
    mask=np.all(delta==delta[:,:1],axis=1);num=int(mask.sum())
    assert num in (1,3,9,27)
    return 3-(1,3,9,27).index(num)
def second_square_direction(vals):
    f=np.asarray(vals,np.int16)%3
    dd=(f[DIR_SHIFT2]-2*f[DIR_SHIFT]+f)%3
    ok=np.all(dd==dd[:,:1],axis=1)&(dd[:,0]!=0)
    return bool(ok.any())

def sparse_projective_forms(m):
    D=[]
    for i in range(m):
        a=np.zeros(m,np.int16);a[i]=1;D.append(a)
    for i,j in itertools.combinations(range(m),2):
        for s in (1,2):
            a=np.zeros(m,np.int16);a[i]=1;a[j]=s;D.append(a)
    return np.array(D,np.int16)
D_SPARSE={m:sparse_projective_forms(m) for m in range(3,9)}

def greedy_squarer_witness(target_vals,max_gates=6,beam=24,legacy=False):
    """Bounded sparse-form beam. Exact membership, canonical RREF deduplication.
    Legacy comparator detects single-square matches only. A miss is UNKNOWN.
    """
    f=np.asarray(target_vals,np.int16)%3;t=f@IQ.astype(np.int16)%3
    if not t.any():return 0,direct_program(f,[]),0
    states=[(np.empty((0,23),np.int16),np.empty(0,np.int16),[])];examined=0
    for depth in range(1,max_gates+1):
        cand=[]
        for B,piv,path in states:
            pool=np.vstack([LIN,B.astype(np.int16)@VT.astype(np.int16)%3])
            M=D_SPARSE[len(pool)]@pool%3;S=M*M%3;raw=S@IQ.astype(np.int16)%3
            R=reduce(raw,B,piv)%3;trem=reduce(t,B,piv)%3
            valid=R.any(axis=1);examined+=int(valid.sum())
            if legacy:hit=np.all(raw==t,axis=1)&valid
            else:hit=(np.all(R==trem,axis=1)|np.all(2*R%3==trem,axis=1))&valid
            if hit.any():
                p=direct_program(f,path+[M[np.flatnonzero(hit)[0]]]);replay(p,f);return depth,p,examined
            if depth==max_gates:continue
            scores=np.minimum(np.count_nonzero(R!=trem,axis=1),np.count_nonzero(2*R%3!=trem,axis=1))
            if legacy:scores=np.count_nonzero(raw!=t,axis=1)
            for j in np.flatnonzero(valid):
                cand.append((int(scores[j]), B, R[j], raw[j], path, M[j]))
        if not cand:break
        # Sort before reducing: only canonicalize candidates that can enter the beam.
        # This is still a bounded heuristic, never used as a lower-bound proof.
        states=[];seen=set()
        for _,B,res,raw,path,m in sorted(cand,key=lambda v:v[0]):
            BB,pp=rref(np.vstack([B,res]));key=raw.tobytes() if legacy else BB.tobytes()
            if key in seen:continue
            seen.add(key);states.append((BB,pp,path+[m]))
            if len(states)==beam:break
    return None,None,examined

class CertifiedAtlas:
    """Reuse exact census + actual circuit recipes; no sampled canonicalization."""
    def __init__(self):
        self.lut=Lookup();self.cost=np.load('r3_five_witnesses.npz')['cost'];self.six=np.load('r3_six_witnesses.npz');self.five={k:v for k,v in np.load('r3_five_explicit_programs.npz').items()}
        self.fi={int(j):i for i,j in enumerate(self.five['atlas_index'])};self.pi={int(j):i for i,j in enumerate(self.six['parallel_indices'])}
        J=json.load(open('r3_six_certificate.json'));self.tri={int(j):w for j,w in zip(J['arbitrary_triple_input_indices'],J['arbitrary_triple_witnesses']) if w is not None}
        self.cache={};self.banks=None
        assert len(self.cost)==len(ATLAS)==167266 and int(WEIGHTS.sum(dtype=np.int64))==3**23
        assert int(self.cost.max())==6 and int(self.six['counts'].max())<=6
    def identify(self,target):
        f=np.asarray(target,np.int16)%3;q=f@IQ.astype(np.int16)%3
        ids,h,g3,g2=self.lut.lookup(q[None,:],True);i,h,g3,g2=map(lambda a:int(a[0]),(ids,h,g3,g2))
        p=P[g2//2][P[g3//2][P[h//2]]];sg=(1+h%2)*(1+g3%2)*(1+g2%2)%3
        rep=ATLAS[i].astype(np.int16)@V%3
        diff=(f-sg*rep[p])%3
        assert not np.any(diff@IQ.astype(np.int16)%3)
        # Prove the composed transporter is an actual invertible affine input map.
        b=X[p[0]];D=np.stack([X[p[9]],X[p[3]],X[p[1]]])-b
        assert np.array_equal(((X@D+b)%3)@np.array([9,3,1]),p) and len(np.unique(p))==27
        return i,p,sg
    def _base_inputs(self,targets,fold_count,i):
        import slice_space_search as s
        if self.banks is None:self.banks=s.bfs()
        _,reach,cost,witness=self.banks
        T=np.asarray(targets,np.int16).reshape(-1,9);q=((T@r.IV2)%3)[:,s.QIDX]@s.POW
        mask=s.submask_for(q);B=witness[mask]
        assert cost[mask]+fold_count==int(self.cost[i])
        return [np.repeat(np.asarray(M,np.int16),3) for M,S in s.witness_squares(B,reach)]
    def _six_inputs(self,i,rep):
        import quadratic_basis_search as qb
        import slice_space_search as s
        from chained_fold import recover_two,Z
        W=self.six
        if W['two_counts'][i]<=6:
            m=r.CHARTS[W['two_charts'][i]];A,bf,cf=(rep[m].reshape(9,3)@r.IVZ%3).T
            g=int(W['two_g'][i]);k=int(W['two_k'][i]);rr=W['two_rr'][i].astype(np.int16)
            ap,B,C=recover_two(A[None,:],bf[None,:],cf[None,:],rr[None,:],np.array([[g]],np.int16),np.array([[k]],np.int16));ap,B,C=(a[0] for a in (ap,B,C))
            inp=self._base_inputs([ap,B,C],2,i);M1=(Z+B[:,None])%3;M2=(Z+C[:,None]+M1*M1)%3
            inp.extend([M1.ravel(),M2.ravel()]);return [v[np.argsort(m)] for v in inp]
        if i in self.pi and W['parallel_counts'][self.pi[i]]<=6:
            j=self.pi[i];m=W['parallel_maps'][j];A,B,C=(rep[m].reshape(9,3)@r.IVZ%3).T
            a,b,c,d,e,g=qb.FORMS[qb.FORM_KEYS[int(W['parallel_forms'][j])]]
            u,v=((np.stack([Z,Z*Z%3],axis=1)@r.invmat(np.array([[a,b],[c,d]],np.int16)))*np.array([e,g])[None,:]%3).T
            bp=(a*B+b*C)%3;cp=(c*B+d*C)%3;ap=(A+e*bp*bp+g*cp*cp)%3
            inp=self._base_inputs([ap,bp,cp],3,i);inp.extend([np.tile(Z,9),(u+bp[:,None]).ravel()%3,(v+cp[:,None]).ravel()%3]);return [t[np.argsort(m)] for t in inp]
        w=self.tri[i];m=np.asarray(w['coordinate_new_to_old'],np.int16);a,u,v,B=s.verify_subspace_program(w['square_inputs'],w['slice_readouts'])
        bank=r.LIN2.copy();inp=[]
        for c in w['square_inputs']:
            M=np.asarray(c,np.int16)@bank%3;inp.append(np.repeat(M,3));bank=np.vstack([bank,M*M%3])
        M0=(Z+B[:,None])%3;S=M0*M0%3;inp.extend([M0.ravel(),(Z+u[:,None]+S).ravel()%3,(-Z+v[:,None]+S).ravel()%3]);return [t[np.argsort(m)] for t in inp]
    def representative_inputs(self,i):
        if i not in self.cache:
            rep=ATLAS[i].astype(np.int16)@V%3;k=int(self.cost[i])
            if k<=5:
                j=self.fi[i];G=self.five['gate_input_readout'][j];m=self.five['input_map'][j];bank=AFF.copy();inp=[]
                for w in G[:k]:
                    v=w[:len(bank)].astype(np.int16)@bank%3;inp.append(v[m]);bank=np.vstack([bank,v*v%3])
            else:inp=self._six_inputs(i,rep)
            assert len(inp)==k;replay(direct_program(rep,inp),rep);self.cache[i]=inp
        return self.cache[i]
    def solve(self,target):
        f=np.asarray(target,np.int16)%3;i,p,sg=self.identify(f);inp=[v[p] for v in self.representative_inputs(i)];prog=direct_program(f,inp);replay(prog,f)
        return {'atlas_id':i,'R':int(self.cost[i]),'stabilizer_order':606528//int(WEIGHTS[i]),'program':prog,'transport_sign':sg,'input_map':p.tolist()}

def pool_signature(pool_squarers):
    """RREF of the complete quotient span, not a sorted list of generators."""
    if not len(pool_squarers):return ()
    q=np.asarray(pool_squarers,np.int16)%3@IQ.astype(np.int16)%3
    B,_=rref(q)
    return tuple(tuple(map(int,b)) for b in B)

def verify_with_stabilizer_fallback(name,vals,beam_r=None,max_gates=6,atlas=None):
    """Certify the minimum even after a beam hit. A missing atlas is not a miss proof."""
    try:
        A=atlas if atlas is not None else CertifiedAtlas()
    except FileNotFoundError:
        return dict(name=name,R=None,upper_bound=beam_r,status='atlas_unavailable_unknown')
    sol=A.solve(vals);k=sol['R']
    if beam_r is not None:assert beam_r>=k
    status=('exact_above_requested_budget' if k>max_gates else
        ('exact_atlas_fallback' if beam_r is None else
         ('beam_optimal_certified' if beam_r==k else 'beam_suboptimal_corrected')))
    return dict(name=name,status=status,**sol)

def build_structured_families():
    x,y,z=X.T;u=np.where(x==2,-1,x);v=np.where(y==2,-1,y);w=np.where(z==2,-1,z);sx=(x*x)%3;sy=(y*y)%3;sz=(z*z)%3
    vals=[('zero',x*0),('constant',x*0+1),('affine_sum',x+y+z),('rank1_quad',x*x),('bilinear_xy',x*y),('quadratic_rank3',sx+sy+sz),('sum_of_products',x*y+y*z+z*x),('cubic_xy2',x*y*y),('cubic_xyz',x*y*z),('atlas_29_deg3',y*y*z+x*z*z-x*x*z+x*x*y),('atlas_259_deg4',x*y*y+x*x*y*z-y*z),('point_indicator',(1-sx)*(1-sy)*(1-sz)),('symmetric_quartic',sx*sy+sy*sz+sz*sx),('ap_indicator',1-(x+y+z)**2),('distinct_ap',(x-y)**2*(1-(x+y+z)**2)),('majority_plus1',((x==1).astype(int)+(y==1)+(z==1)>=2).astype(int)),('positive_sum',(u+v+w>0).astype(int)),('nonzero_parity',((sx+sy+sz)%2).astype(int)),('all_nonzero',sx*sy*sz)]
    return [(name,np.asarray(f,np.int16)%3) for name,f in vals]

def metrics(f):
    c=f@IV%3;degree=int(np.max(r.DEG[c!=0],initial=0));axes=axis_matrix_ranks(f);sr=exact_slice_rank_3x3x3(f,axes);cl,ch=cp_rank_bounds(f,axes);s=nonlinearity_dimension(f);ls=second_square_direction(f)
    lower=max(0,degree-1,s+(s>0 and not ls))
    return dict(degree=degree,axis_ranks=axes,slice_rank=sr,cp_rank_lower=cl,cp_rank_upper=ch,nonlinear_dimension=s,constant_nonzero_second_difference=ls,structural_lower_bound=lower)

def run_probe(num_random=200,seed=20261219,beam=24):
    t=time.perf_counter();rng=np.random.default_rng(seed);A=CertifiedAtlas();specs=build_structured_families();ns=len(specs);specs.extend((f'rand_{i:03d}',rng.integers(0,3,27,dtype=np.int16)) for i in range(num_random))
    rows=[];witness=[]
    for j,(name,f) in enumerate(specs):
        m=metrics(f);sol=A.solve(f);R=sol['R'];assert m['structural_lower_bound']<=R
        bh,bp,n=greedy_squarer_witness(f,beam=beam);assert bh is None or bh>=R
        # Compare the single-square check for named examples only.
        old,_,_=greedy_squarer_witness(f,beam=beam,legacy=True) if j<ns else (None,None,None)
        assert old is None or old>=R
        row=dict(name=name,kind='structured' if j<ns else 'random',**m,atlas_id=sol['atlas_id'],stabilizer_order=sol['stabilizer_order'],R=R,beam_R=bh,legacy_R=old,beam_candidates=n,status='exact_atlas_fallback' if bh is None else ('beam_optimal_certified' if bh==R else 'beam_suboptimal_corrected'))
        rows.append(row);witness.append(dict(name=name,truth=f.tolist(),**sol))
        if j<ns:print(name,'deg',m['degree'],'sr',m['slice_rank'],'CP',m['cp_rank_lower'],m['cp_rank_upper'],'s',m['nonlinear_dimension'],'lb',m['structural_lower_bound'],'R',R,'beam',bh,'old',old,flush=True)
        elif (j-ns+1)%25==0:print('random',j-ns+1,'statuses',dict(Counter(a['status'] for a in rows[ns:])),flush=True)
    # AGL and affine output perturbations: verify all exact values/witnesses and cache reuse.
    equiv=0;alt_sr=set()
    for base_id in (9,10,11,12):
        f=specs[base_id][1];orig=A.solve(f)
        for j in rng.integers(0,len(P),32):
            h=(f[P[j]]*int(rng.integers(1,3))+rng.integers(0,3,4)@AFF)%3
            q=A.solve(h);assert q['atlas_id']==orig['atlas_id'] and q['R']==orig['R'];equiv+=1
            alt_sr.add((base_id,exact_slice_rank_3x3x3(h)))
    out=dict(result='PASS',structured=ns,random=num_random,seed=seed,beam_width=beam,truth_entries=len(rows)*27,transported_truth_entries=equiv*27,transport_tests=equiv,distinct_cached_representatives=len(A.cache),beam_status=dict(Counter(a['status'] for a in rows)),random_exact_R_hist=dict(Counter(a['R'] for a in rows if a['kind']=='random')),random_slice_rank_hist=dict(Counter(a['slice_rank'] for a in rows if a['kind']=='random')),structured_legacy_misses=sum(a['legacy_R'] is None for a in rows[:ns]),structured_new_misses=sum(a['beam_R'] is None for a in rows[:ns]),coordinate_slice_rank_variation=sorted(alt_sr),seconds=round(time.perf_counter()-t,3),structured_rows=rows[:ns])
    Path('f3_probe_audit.json').write_text(json.dumps(out,indent=2));Path('f3_probe_witnesses.json').write_text(json.dumps(witness,separators=(',',':')))
    with open('f3_divergence_log.csv','w',newline='') as fh:
        dw=csv.DictWriter(fh,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    print({k:v for k,v in out.items() if k!='structured_rows'},flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--random',type=int,default=200);p.add_argument('--seed',type=int,default=20261219);p.add_argument('--beam',type=int,default=24);a=p.parse_args();run_probe(a.random,a.seed,a.beam)

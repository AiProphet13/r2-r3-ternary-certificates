"""Search the universal triple fold with arbitrary bivariate gauge B.
The gauge must be jointly realizable with the 3 slices within 3 squares.
"""
import itertools,json,time
import numpy as np
import prime_atta_r3 as r
import slice_space_search as s
import quadratic_basis_search as qb
from chained_fold import two,recover_two,verify_two,Z

ALL=np.array(list(itertools.product(range(3),repeat=9)),dtype=np.int16)
RAW=((ALL@r.IV2)%3)[:,s.QIDX]@s.POW
BP=qb.qpt(ALL)
def compile_four(t,cost,witness,reachable):
    raw=((t@r.IV2)%3)[:,s.QIDX]@s.POW;U=s.submask_for(raw)
    S=witness[U];gates=s.witness_squares(S,reachable);bank=r.LIN2.copy();prog=[]
    for inner,out in gates:
        w=s.solve(bank,inner);prog.append(w.tolist());bank=np.vstack([bank,out])
    read=[s.solve(bank,v).tolist() for v in t]
    r.ck(np.array_equal(s.verify_subspace_program(prog,read),t),'four slice replay')
    return prog,read

def search(f,lut,cost,witness,reachable):
    n=len(f);out=[None]*n;counts=[]
    for i,t in enumerate(f):
        found=False;hits=0;tests=0;st=time.perf_counter()
        for ci,chart in enumerate(r.CHARTS):
            A,b,c=((t[chart].reshape(9,3)@r.IVZ)%3).T
            B=ALL
            for e,g,w in itertools.product(range(3),(1,2),range(3)):
                aa=g*(A-e*B*B)%3;bf=g*(b+e*B-w)%3;cf=g*(c-e)%3
                D=(bf+B*(1+cf))%3;K=(cf-1+B*B)%3
                c1=(cf-1+D)%3;c2=(cf-1-D)%3;ap=(aa+K*K+D*D)%3
                p0,p1,p2=qb.qpt(ap),qb.qpt(c1),qb.qpt(c2)
                cand=np.flatnonzero((lut[p0,p1,p2]<=3)&(lut[BP,p1,p2]<=3)&(lut[BP,p0,p1]<=3)&(lut[BP,p0,p2]<=3))
                tests+=len(B);hits+=len(cand)
                for j in cand:
                    T=np.stack([ap[j],c1[j],c2[j],B[j]])
                    Q=((T@r.IV2)%3)[:,s.QIDX]@s.POW
                    U=s.submask_for(Q)
                    if cost[U]>3:continue
                    prog,read=compile_four(T,cost,witness,reachable)
                    a,u,v,bb=s.verify_subspace_program(prog,read)
                    S=(Z+bb[:,None])**2%3
                    result=(g*(a[:,None]+(Z+u[:,None]+S)**2+(-Z+v[:,None]+S)**2)+e*S+w*Z)%3
                    r.ck(np.array_equal(result.reshape(27),t[chart]),'full triple replay')
                    out[i]=dict(index=i,count=len(prog)+3,coordinate_new_to_old=chart.tolist(),square_inputs=prog,slice_readouts=read,e=e,g=g,w=w,truth_table=t.tolist())
                    found=True;break
                if found:break
            if found:break
        counts.append(dict(index=i,found=found,gauges_tested=tests,passed_triple_prefilter=hits,seconds=round(time.perf_counter()-st,3)))
        print('nonaffine gauge',counts[-1],flush=True)
    return out,counts

def main():
    a=json.load(open('chained_fold_audit.json'));old=json.load(open('six_threshold.json'))
    ix=a['residual_triple_indices'];f=np.array([old['residual_examples'][i]['truth_table'] for i in ix],dtype=np.int16)
    layers,reachable,cost,witness=s.bfs();lut=s.table(layers,cost)
    out,counts=search(f,lut,cost,witness,reachable)
    js=dict(residual_indices=ix,results=counts,witnesses=out)
    open('triple_gauge_audit.json','w').write(json.dumps(js,indent=2))
if __name__=='__main__':main()

"""Second fifth-gate sweep without ANY fifth-extension stabilizer reduction.
Every no-bias projective square input of each retained V4, 81 readouts,
including degenerate gates. Compare <=5 coverage to the flag sweep.
"""
import pickle,time,json
import numpy as np
from r3_five_tree import Q,VT,IQ,LIN,proj,dig
from r3_function_lookup import Lookup,C,W
def main():
    st=time.perf_counter();lut=Lookup();a=np.load('r3_five_witnesses.npz');best=a['cost']
    with open('r3_five_tree.pkl','rb') as f:tree=pickle.load(f)
    uniq={}
    for B,piv,S,path in tree[3]:uniq.setdefault(B.tobytes(),B)
    seen=np.zeros(len(C),bool);D=proj(7);readout=dig(4);tested=0
    for i,B in enumerate(uniq.values()):
        M=D@np.vstack((LIN,B@VT%3))%3;R=(M*M%3)@IQ%3;g=readout@B%3
        q=((R[:,None,:]+g[None,:,:])%3).reshape(-1,len(Q))
        for k in range(0,len(q),20000):
            ids=lut.lookup(q[k:k+20000]);seen[ids]=True
        tested+=len(q)
    # V4 itself is included via redundant/affine square readout modulo V4,
    # so all earlier functions are also covered by this all-input sweep.
    assert np.array_equal(seen,best<=5)
    js=dict(result='PASS',unreduced_projective_square_inputs=len(D),V4_parents=len(uniq),candidate_outputs_tested=tested,covered_orbits=int(seen.sum()),uncovered_orbits=int((~seen).sum()),seconds=time.perf_counter()-st)
    print(js,flush=True);open('r3_five_raw_crosscheck.json','w').write(json.dumps(js,indent=2))
if __name__=='__main__':main()

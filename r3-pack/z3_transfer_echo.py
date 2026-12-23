"""Finite 1+1-dimensional pure Z3 gauge toy model, NOT four-dimensional Yang-Mills.
Temporal-gauge Wilson transfer weight, spatial periodic link ring; projector
onto gauge-invariant functions of the total holonomy. Numerical stress test.
"""
import itertools,json,math
import numpy as np
from pathlib import Path

def model(L,beta,eps=0):
    X=np.array(list(itertools.product(range(3),repeat=L)),np.int16)
    hol=X.sum(1)%3
    V=(hol[:,None]==np.arange(3)[None,:]).astype(float)/math.sqrt(3**(L-1))
    P=V@V.T
    # Normalized one-link kernel, stable even for large beta.
    q=math.exp(-1.5*beta)
    W=np.full((3,3),q/(1+2*q));np.fill_diagonal(W,1/(1+2*q))
    T=W.copy()
    for _ in range(L-1):T=np.kron(T,W)
    if eps:
        B=np.exp(eps*np.cos(2*np.pi*X[:,0]/3))
        T=B[:,None]*T*B[None,:]
        T/=np.linalg.eigvalsh(T)[-1]
    physical=V.T@T@V
    eig=np.linalg.eigvalsh(physical)[::-1]
    leakage=T@V-V@physical
    echo=np.linalg.eigvalsh(leakage.T@leakage)[-1]
    proj_err=np.max(np.abs(P@P-P));comm=np.linalg.norm(T@P-P@T,ord='fro')
    assert proj_err<1e-12
    if not eps:
        r=(1-q)/(1+2*q);expected=np.array([1,r**L,r**L])
        assert np.max(np.abs(eig-expected))<2e-12
        assert echo<1e-20
        gap= -L*math.log(r) if r>0 else None
    else:gap=-math.log(eig[1]/eig[0]) if eig[1]>0 else None
    return dict(L=L,beta=beta,broken_eps=eps,states=len(X),physical_dimension=3,physical_eigenvalues=eig.tolist(),gap_lattice_units=gap,echo_norm=float(echo),commutator_frobenius=float(comm))

def main():
    rows=[]
    for L in (2,3,4,5):
        for beta in (0.2,0.5,1,2,4,8,16):rows.append(model(L,beta))
        for eps in (0.001,0.01,0.1,0.5):rows.append(model(L,2,eps))
    data=dict(result='PASS',model='periodic 1+1d Z3 pure gauge holonomy transfer matrix',cases=len(rows),preserved_cases=sum(a['broken_eps']==0 for a in rows),max_unbroken_echo=max(a['echo_norm'] for a in rows if not a['broken_eps']),broken_cases=sum(a['broken_eps']>0 for a in rows),minimum_broken_echo=min(a['echo_norm'] for a in rows if a['broken_eps']),rows=rows,warning='Gap is dimensionless at finite lattice spacing; compressed eigenvalues in broken cases are diagnostics only, not an invariant-sector spectrum. No SU(3), four-dimensional or continuum claim.')
    assert data['minimum_broken_echo']>0
    Path('z3_transfer_echo_audit.json').write_text(json.dumps(data,indent=2));print({k:v for k,v in data.items() if k!='rows'})
    print('L=3:',[(a['beta'],a['gap_lattice_units'],a['echo_norm']) for a in rows if a['L']==3 and not a['broken_eps']])
if __name__=='__main__':main()

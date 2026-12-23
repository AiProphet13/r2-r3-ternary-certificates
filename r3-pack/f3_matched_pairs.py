import json,numpy as np
import f3_complexity_probe as p

def main():
    A=p.CertifiedAtlas();out=[]
    for i,j in [(153,259),(34,259),(71,869),(5189,2945)]:
        pair=[]
        for k in (i,j):
            f=p.ATLAS[k].astype(np.int16)@p.V%3
            m=p.metrics(f);q=A.solve(f)
            pair.append(dict(terms=[dict(exponents=p.r.EX3[t].tolist(),coefficient=int(p.ATLAS[k,t])) for t in np.flatnonzero(p.ATLAS[k])],truth=f.tolist(),**m,**q))
        equal=[key for key in ('degree','axis_ranks','slice_rank','cp_rank_lower','cp_rank_upper','nonlinear_dimension','constant_nonzero_second_difference','structural_lower_bound') if pair[0][key]==pair[1][key]]
        out.append(dict(ids=[i,j],equal_invariants=equal,records=pair))
        print(i,j,'R',pair[0]['R'],pair[1]['R'],'equal',equal,flush=True)
    # Exercise every triple-fold exact-six representative, and 16 parallel ones.
    ts=[i for i in A.tri if A.cost[i]==6]
    ps=[i for i,j in A.pi.items() if A.cost[i]==6 and A.six['parallel_counts'][j]<=6][:16]
    for i in ts+ps:A.solve(p.ATLAS[i].astype(np.int16)@p.V%3)
    data=dict(result='PASS',pairs=out,additional_triple_fold_probes=len(ts),additional_parallel_probes=len(ps),additional_truth_entries=(len(ts)+len(ps))*27)
    open('f3_matched_pairs.json','w').write(json.dumps(data,indent=2))
if __name__=='__main__':main()

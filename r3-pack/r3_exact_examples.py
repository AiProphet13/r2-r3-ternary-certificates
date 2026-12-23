"""Two compact exact-six examples with direct 6-square readouts."""
import json,numpy as np
import prime_atta_r3 as r
F=np.load('r3_affine_orbits.npz');K=np.load('r3_five_witnesses.npz')['cost'];c=F['coefficients'];w=F['orbit_weights']
x,y,z=r.X3.T
def sq(q):return q*q%3
examples=[]
# Degree-four example.
u,v,t=z-y,x,y
s1=sq(v);s2=sq(1+u+s1);s3=sq(u-1-s2);s4=sq(u)
A=(1-v-s1+s3+s4)%3;B=(-1+u-s2+s4)%3;CC=(-1+u-v-s1-s2+s4)%3
s5=sq(t+B);s6=sq(t+CC+s5);f=(A+s6)%3
q=(x*y*y+x*x*y*z-y*z)%3
assert np.array_equal(q,f) and np.array_equal(f,r.truth(c[259:260])[0]) and K[259]==6
examples.append(dict(atlas_id=259,degree=4,polynomial='x*y^2+x^2*y*z-y*z',change_of_variables='u=z-y, v=x, w=y',squares=['v^2','(1+u+s1)^2','(u-1-s2)^2','u^2','(w+B)^2','(w+C+s5)^2'],A='1-v-s1+s3+s4',B='-1+u-s2+s4',C='-1+u-v-s1-s2+s4',output='A+s6',truth=f.tolist(),orbit_weight=int(w[259]),exact_cost=6))
# Degree-six example.
u,v,t=z,x,y
s1=sq(v-u);s2=sq(u+v);s3=sq(s2-s1);s4=sq(u)
A=(-s2+s3+s4)%3;B=(1+s1+s2-s3+s4)%3;CC=(-1+s1+s2+s3+s4)%3
s5=sq(t+B);s6=sq(t+CC+s5);f=(A+s6)%3
q=(y*y+x*z+x*x*y+x*x*y*y*z*z)%3
assert np.array_equal(q,f) and np.array_equal(f,r.truth(c[55982:55983])[0]) and K[55982]==6
examples.append(dict(atlas_id=55982,degree=6,polynomial='y^2+x*z+x^2*y+x^2*y^2*z^2',change_of_variables='u=z, v=x, w=y',squares=['(v-u)^2','(u+v)^2','(s2-s1)^2','u^2','(w+B)^2','(w+C+s5)^2'],A='-s2+s3+s4',B='1+s1+s2-s3+s4',C='-1+s1+s2+s3+s4',output='A+s6',truth=f.tolist(),orbit_weight=int(w[55982]),exact_cost=6))
# Telemetry per branch, degree-four subclass, and exact polynomial degree.
stats=[]
for pref in np.unique(c[:,r.HIGH],axis=0):
 m=np.all(c[:,r.HIGH]==pref,axis=1);bad=m&(K==6)
 stats.append(dict(high_signature=pref.tolist(),orbits=int(m.sum()),six_orbits=int(bad.sum()),weighted_functions=int(w[m].sum(dtype=np.int64))*81,weighted_six=int(w[bad].sum(dtype=np.int64))*81,six_pct=float(w[bad].sum()/w[m].sum()*100)))
out=dict(result='PASS',examples=examples,subclass_telemetry=stats)
open('r3_exact_examples.json','w').write(json.dumps(out,indent=2))
print('explicit examples independently verified',len(examples))
for m in [(c[:,r.TOP]!=0),(c[:,r.TOP]==0)&np.any(c[:,r.D5]!=0,axis=1),(c[:,r.TOP]==0)&~np.any(c[:,r.D5]!=0,axis=1)]:
 print('weights',int(w[m].sum())*81,'<=5 pct',100*w[m&(K<=5)].sum()/w[m].sum())

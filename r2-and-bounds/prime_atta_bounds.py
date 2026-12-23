"""Exact integer checks for the counting vs. split-bank bounds."""
from fractions import Fraction
from math import prod
import json

def count_bound(n,k):
    return Fraction(3**k * prod(3**(n+j)+1 for j in range(k)),2**k)
def quotient_size(n):
    return 3**(3**n-n-1)
def ratio(n,k):
    return count_bound(n,k)/quotient_size(n)
def lower(n):
    k=0
    while ratio(n,k)<1:k+=1
    return k
def upper(n):
    return min((3**m+3**(n-m)+n-2*m-2,m) for m in range(n+1))
def main():
    table=[]
    for n in range(1,8):
        l=lower(n);u,m=upper(n)
        table.append(dict(n=n,count_lower=l,exact_known={1:1,2:3,3:6}.get(n),
            construction_upper=u,split=m,excluded_k=l-1,
            ratio_at_excluded_k=float(ratio(n,l-1))))
    assert ratio(4,9)<1 and ratio(5,17)<1
    assert upper(4)==(16,2) and upper(5)==(33,3)
    for n in range(1,8):
        for m in range(n+1):
            # m base variables, r folded variables; non-affine monomials,
            # shared unary squares, two fold gates per internal ternary node.
            r=n-m
            assert 3**m-m-1+r+3**r-1==3**m+3**r+n-2*m-2
    rec=dict(result='PASS',table=table,
        exact_ratio_r4_9=str(ratio(4,9)),exact_ratio_r5_17=str(ratio(5,17)),
        ratio_r4_9=float(ratio(4,9)),ratio_r5_17=float(ratio(5,17)))
    print(json.dumps(rec,indent=2));open('prime_atta_bounds.json','w').write(json.dumps(rec,indent=2))
if __name__=='__main__':main()

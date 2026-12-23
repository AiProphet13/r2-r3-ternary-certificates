"""Independent exhaustive computation of R(2): the fewest GF(3) squaring gates needed for any function F3^2 -> F3.

Model (the packs' model, written from scratch here): affine combinations of the inputs and of earlier gate outputs are free; each gate
squares ONE such combination (cost 1); a function has cost k if it lies in the affine span of {1, x, y, g1..gk} for some gate chain.
Functions are vectors of their 9 values (one per point of F3^2). No code from the packs is used.

usage: python -I -B -X utf8 r2_independent.py
"""
import numpy as np

W = 3 ** np.arange(9)


def codes(arr):
    return (arr.astype(np.int64) @ W)


pts = [(x, y) for x in range(3) for y in range(3)]
one = np.ones(9, dtype=np.int64)
xs = np.array([p[0] for p in pts], dtype=np.int64)
ys = np.array([p[1] for p in pts], dtype=np.int64)
v0 = np.array([(a * one + b * xs + c * ys) % 3 for a in range(3) for b in range(3) for c in range(3)], dtype=np.int64)
cost = {int(c): 0 for c in codes(v0)}
level = [v0]
subspaces_seen = 0
for k in (1, 2, 3, 4):
    nxt, seen = [], set()
    for V in level:
        vcodes = set(int(c) for c in codes(V))
        for g in np.unique((V * V) % 3, axis=0):
            if int(codes(g[None, :])[0]) in vcodes:
                continue  # the square is already in the span: it adds nothing
            newV = np.concatenate([(V + c * g) % 3 for c in (0, 1, 2)])
            key = hash(tuple(sorted(int(c) for c in codes(newV))))
            if key in seen:
                continue
            seen.add(key)
            nxt.append(newV)
            for c in codes(newV):
                cost.setdefault(int(c), k)
    subspaces_seen += len(nxt)
    print("gates %d: %d distinct spans, functions reached so far: %d of 19683" % (k, len(nxt), len(cost)))
    level = nxt
    if len(cost) == 3 ** 9:
        break
hist = {}
for c in cost.values():
    hist[c] = hist.get(c, 0) + 1
print("exact cost histogram:", dict(sorted(hist.items())), "total", sum(hist.values()))
print("R(2) =", max(cost.values()), "(every one of the 19,683 functions reached)" if len(cost) == 19683 else "(NOT all functions reached)")

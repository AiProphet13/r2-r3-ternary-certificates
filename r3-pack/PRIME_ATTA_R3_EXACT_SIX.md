# PRIME–ATTA exact three-input ternary square-gate complexity

## Result

**R(3)=6**, where an arbitrary affine combination of inputs and already computed values is free, and one GF(3) squaring costs one gate. The previously verified six-square upper certificate covers all functions. The new complete unrestricted five-square search excludes 13,303 affine-equivalence orbits, so six is necessary. This is a reproducible, computer-assisted finite proof, not a Lean formalization or a physical hardware estimate.

## Exact census

| Minimal square count | Affine orbit count | Actual functions |
|---:|---:|---:|
|0|1|81|
|1|1|2,106|
|2|3|170,586|
|3|18|33,036,822|
|4|866|17,337,735,558|
|5|153,074|6,982,369,862,994|
|6|13,303|625,856,676,840|
|Total|167,266|7,625,597,484,987|

The 0–5 witnesses were reconstructed into explicit gate/readout programs and verified on all 27 inputs for all 153,963 covered orbit representatives (4,157,001 truth entries). All representatives have an independently verified <=6 program in the bundled previous upper-bound certificate.

## Completeness of the five-square circuit enumeration

Let A=span(1,x,y,z), and V=span(A,s1,...,sk). Remove any square whose output is in the previous V, substituting its free affine expression thereafter. The surviving gate chain increases quotient dimension by exactly one per gate. Any new square input is an element of V. Adding a constant to M changes M² by 2cM+c², which belongs to V; changing input sign does not change its square. Thus all projective, zero-constant inputs in a basis of V/span(1) suffice. Any nonzero square extension gives a line in the quotient by V: the actual square can differ from a chosen line representative by a sign and an element of V. Those differences are absorbed by free affine readout and overall sign.

Modulo A, all spaces are represented by exact RREF matrices over GF(3) with 23 columns. Generate all possible squares from the 3 affine-linear input coordinates and k existing quotient basis vectors. Reduce squares modulo V, drop the zero residue, identify proportional nonzero residues, and enumerate extension-line orbits under the inherited stabilizer. Each retained extension has an actual square input witness. Each stabilizer action and orbit partition is checked (disjointness, covering, orbit-stabilizer relation). The inherited subgroup need not be the full stabilizer of the child: using a smaller subgroup retains extra representatives, never excludes reachable circuits.

Every first nonredundant gate maps to span(A,x²) under AGL(3,3). Its stabilizer has order 23,328. At depth two, use full stabilizers of the two reachable subspaces, of orders 3,888 and 972. For later depths retain inherited flag stabilizers and merge identical RREF matrices only after the complete extension step. Because a reachable subspace rather than its ordered generating flags determines possible future squares, this merge is sound.

| Depth | Retained flag reps | Distinct RREF subspaces | Fully merged AGL subspace orbits |
|---:|---:|---:|---:|
|1|1|1|1|
|2|2|2|2|
|3|14|13|12|
|4|313|261|167|

The safe flag tree was generated in 0.653 seconds. The true orbit counts were computed subsequently by invariant projective-point orbit-ID signatures and an exact anchor-stabilizer merge for every collision class (see r3_subspace_orbits.py). These fully merged counts are telemetry; the exhaustive proof uses the safe redundant flag/RREF cover.

Enumerate outputs at each depth 0 through 4. At depth 5 enumerate every extension-line orbit for each of the 261 retained four-dimensional spaces. For every actual representative square s, all 81 output cosets s+g with g in V/A are considered, modulo overall sign. This captures every output involving the last gate; earlier-space outputs are already included. The search found 54,408 fifth-extension representatives, generating 4,407,048 candidate outputs. Degree-six branch was checked first: 17,315 extensions generated 1,402,515 outputs, leaving 12,034 degree-six orbits unhit. All remaining degree classes were then tested.

Independent final-stage crosscheck: enumerate all 1,093 projective no-constant square inputs for every V4 parent, without any fifth-extension orbit pruning, and all 81 shifts. 23,107,113 candidate outputs; identical 153,963 hits and 13,303 exclusions. This crosscheck deliberately includes redundant inputs and output overlaps.

### Function-orbit index

The existing degree-filtration orbit census is used: 167,266 reps with weights summing to 3^23, independently checked by Burnside's lemma. Construct a new complete membership lookup by enumerating the 59,049 high signatures, followed by the 16 canonical high classes' complete 2,187 x 729 lower coefficient tables. Every low entry belongs to a known atlas orbit and carries selected transporters. Independently reconcile its exact multiplicity across high signatures with the original weight for each orbit. All 25,509,168 low entries filled; all 167,266 weights reconcile; all representatives map to their precise atlas ID. On each found witness, explicit input transporters were composed, tested to be invertible affine maps, and the actual canonical truth table directly replayed with the sign and affine correction.

Thus any absent orbit cannot be represented by a circuit with <=5 gates: all reachable nonredundant chains and their final readouts have been exhausted. The previous six-square certificate supplies a real witness to all absent orbits, proving their cost exactly six. No reliance on an assumed maximum degree of a fifth square, a group-size division as an upper bound, a heuristic template, or randomized search.

## Branch telemetry

| Branch | All orbits | Exactly six | Weighted <=5 pass rate |
|---|---:|---:|---:|
|Degree 6|111,368|12,034|88.82896872%|
|Degree 5|53,188|1,245|97.65194659%|
|Degree <=4|2,710|24|99.49270004%|

Within degree six, grouping the seven canonical degree-four quadratic forms by rank:
| Rank | Orbits | Exactly six | Weighted exactly-six rate |
|---:|---:|---:|---:|
|0|272|60|31.42700695%|
|1|4,740|667|16.14929973%|
|2|36,504|3,954|11.31012975%|
|3|69,852|7,353|10.78162957%|

Rank 3 contributes the greatest absolute number; rank 0 is the most resistant per capita. All sixteen high signature subclasses are tabulated in r3_exact_examples.json.

## Two compact exact-six examples

1. f=x*y²+x²*y*z-y*z (total reduced degree four), atlas index 259.
2. f=y²+x*z+x²*y+x²*y²*z² (degree six), atlas index 55982.

Both are among the exhaustive unhit orbits, and both have an independent direct six-square expression in r3_exact_examples.json. For the degree-four example, take (u,v,w)=(z-y,x,y):
    s1=v²
    s2=(1+u+s1)²
    s3=(u-1-s2)²
    s4=u²
    A=1-v-s1+s3+s4
    B=-1+u-s2+s4
    C=-1+u-v-s1-s2+s4
    s5=(w+B)²
    s6=(w+C+s5)²
    f=A+s6.
All arithmetic in GF(3). This direct expression checks all 27 points.

## Reproduction

Python 3.10+, NumPy, no internet. Extract this archive; the prior universal-six archive is included for the upper bound. The dependencies used below (prime_atta_r3.py and r3_affine_orbits.py) and orbit atlas are also included at the root.

    python r3_five_tree.py
    python r3_function_lookup.py
    python r3_five_decider.py
    python replay_r3_five.py
    python r3_five_raw_crosscheck.py
    python r3_subspace_orbits.py
    python r3_exact_examples.py

The intermediate lookup .npy tables (~220 MB) are regenerated, not shipped. The pickle generated by the tree script is a local scratch intermediate; regenerate rather than loading an untrusted pickle. Results are deterministic. r3_five_witnesses.npz contains exact cost per atlas index, original circuit input truth vectors, and the source quotient representative. r3_five_explicit_programs.npz contains gate input affine readouts, output readouts, invertible input map, output sign, and affine correction for all <=5 witnesses; basis order [1,x,y,z,s1,...], and affine correction order as the original coefficient index order (1,z,y,x). The previous archive supplies <=6 witnesses for all indices.

The repeatable first-stage clock times in this environment: flag tree <1 s, orbit lookup 10.2 s, full output sweep 12.0 s, explicit witness replay 8.6 s, raw crosscheck 7.0 s. These are program runtime, not gate latency. No physical device or live EDEN/Matrix runtime was changed.

# PRIME–ATTA: R(4), low-degree exact-six census, and formal proof handoff
2026-12-19. Model: arbitrary GF(3) affine operations are free, each nonlinear square costs one. R(n) is the maximum over all functions on n trits of their minimum square count. All computation is on residue trits 0,1,2 (2 = -1).

## Executive results
- R(1)=1, R(2)=3, R(3)=6. R(3) is established by the prior external computer-assisted certificate; not yet a Lean theorem.
- 10 <= R(4) <= 16, 18 <= R(5) <= 33, and R(n)=Theta(3^(n/2)), by exact counting plus a constructive bank/fold argument.
- The triangular hypothesis fails at n=5. The upper/lower asymptotic constant ratio is <= sqrt(2) on even n and <= 4/sqrt(6) on odd n for this particular construction.
- New general degree theorem: deg(f) <= k+1 for any k-squarer program. Exact complexity of any point-indicator over n>=1 trits is 2n-1.
- Universal R4 16-square compiler implemented; optimized sample witnesses at 13,14,15 squares. No universal 13-,14-, or 15-square claim and no proof of individual minimality.
- All 24 exact-six orbits of degree <=4 audited: 1 degree-three plus 23 degree-four. Each six-square witness replayed; all 936 affine-plane restrictions individually classified.
- Lean 4 source draft includes actual circuit semantics, identities, arithmetic checks, two explicit Atlas witnesses, and theorem interfaces with explicit unproved certificate premises. Lean/Lake are not installed in this execution environment; the source has NOT been compiled. No claim of kernel-checked R(3)=6 or full asymptotic proof.

## 1. Counting lower bound
An arbitrary function on F3^n has 3^n trits. Quotienting by the n+1-dimensional affine function space leaves Q(n)=3^(3^n-n-1) classes (including the zero class).

At gate j, allow a linear combination of the n inputs and j-1 previously computed squares. Removing the constant term is justified because (M+b)^2-M^2=2bM+b^2 lies in the previously available affine span. Coefficient vectors modulo sign give at most (3^(n+j-1)+1)/2 choices (zero is included). A padded k-gate chain has at most 3^k affine-output quotient readouts. Hence
N(n,k) <= 3^k prod_{j=1..k} (3^(n+j-1)+1)/2.
This bound counts programs and can overcount function classes. It is not an exact function count.

Exact integer comparisons:
- N(4,9)/Q(4) <= 0.48343873075637905.
- N(5,17)/Q(5) <= 0.000023029686812643327.

Thus R(4)>=10 and R(5)>=18. See prime_atta_bounds.py/json for exact rational values and n=1..7.

Since each factor is <= 3^(n+j-1), if k=R(n) then 3^n-n-1 <= nk+k(k+1)/2. Completing the square gives, for n>=2,
k >= sqrt(2*3^n + n^2-n-7/4) - n - 1/2
  >= sqrt(2)*3^(n/2)-n-1/2.
This is a counting argument about worst-case arbitrary truth tables, not a lower bound for explicit polynomial-time functions or a resolution of P vs NP.

## 2. Constructive universal upper bound
All reduced monomials of m variables, exponents in {0,1,2}, span the function ring. The affine monomials cost zero. Generate the m pure squares first. For each higher-support monomial M=N*x_i^e, e=1 or 2, its smaller-support N and N^2 are already available (reduce powers by x^3=x); x_i^(2e)=x_i^2. Thus M=N^2+x_i^2-(N+x_i^e)^2 costs one additional square. The full bank costs 3^m-m-1.

If f=A+zB+z^2 C, then
f=(A+B^2+C^2)-z^2-(z+B)^2-(z^2+C)^2.
The identity holds pointwise over F3 since z^4=z^2. The three child functions are arbitrary functions in one fewer variable. For r=n-m folded axes, compute each unary square once (r), then build 3^r-1 coupling squares, since T(0)=0 and T(r+1)=3T(r)+2. Therefore
R(n)<=3^m+3^(n-m)+n-2m-2.
Choose m=ceil(n/2). Even n -> 2*3^(n/2)-2; odd n -> 4/sqrt(3)*3^(n/2)-3. This proves Theta(3^(n/2)), with the parity-dependent ratios stated above.

For n=4,m=2: 6-square bivariate bank, one shared w^2, six inner fold squares, one shared z^2, two final fold squares = 16. A monomial implementation has nonlinear depth at most 4. The square count is not a physical area, runtime, latency, or energy benchmark versus the 40-MUX3 direct selector tree.

## 3. R4 executable experiment
r4_compiler.py implements a constructive universal fallback and a cost search:
* 2,345 reachable bivariate quotient subspaces (all bank dimensions).
* Vary invertible linear charts; 18 quadratic correction forms; chained two-fold and affine-gauge triple-fold outer alternatives.
* Search shared bank membership via bitset intersection; reconstruct actual affine coefficients at every square.
* Every compiled witness is a full gate program, not just a template-fit estimate.

Deterministic NumPy generator seed 20261219. First 128 random truth tables, 64 charts:
| Gate count | Number |
|---:|---:|
|13|3|
|14|109|
|15|16|
|16|0|
Tested 16,414 outer plans, 27.992 s in this run. Fallback 16-gate circuits and selected optimized circuits both passed 10,368 input evaluations.
Refinement on first 32 truth tables, 512 charts: 1 at 13, 31 at 14; 32,824 outer plans, 18.209 s. This is a refinement of a subset, not a statistically independent 32-function sample. No 12-gate result was found in those runs.

replay_r4_witnesses.py independently uses pure Python, validates affine bijectivity of every input map, evaluates every explicit gate program and compares every input with the saved target. 160 programs, 12,960 truth entries, zero failures. All declared nonlinear gates are syntactically live. The witness budgets are upper bounds, not minima. The 16-square universal bound remains intact; the 128/128 success below 16 does not establish universal coverage.

## 4. Audit of the 24 low-degree exact-six orbits
Using the exhaustive R3 atlas and five-gate exclusion table, 24 exact-six orbits have reduced total degree <=4: one degree-three orbit (Atlas #29; 629,856 actual functions), and 23 degree-four orbits (476,958,456 actual functions). Weighted total 477,588,312. The 24 six-square circuits replayed on 648 truth entries. Their exact lower bound derives from the prior unrestricted five-gate enumeration (not from these replays).

All 13 projective normal directions and three offsets per direction were enumerated; the bivariate restrictions were assigned exact cost using the complete bivariate reachable-subspace BFS. 936 plane restrictions:
|Exact square cost|Count|
|---:|---:|
|0|4|
|1|12|
|2|151|
|3|769|

Only Atlas #29, #1768, #2470 have at least one exact-three restriction in every parallel family. Atlas #259 has 33 cost-three restrictions, one cost-two, two cost-one, and three affine restrictions. The x=0,1,-1 family has costs 2,1,1. Atlas #29 has 13 cost-three and 26 cost-two restrictions. The hard-plane intuition is suggestive, but different restrictions can share gates; one cannot add their minimum costs to deduce a lower bound. Since R(2)=3, even the first-gate hyperplane bound cannot directly prove a three-input lower bound of six; it gives at most R(2)+1=4 for that test. At n=4 it gives at most 7, still below the counting lower bound 10. Use it as a structural search filter, not a proof of 10 or 11.

Atlas #259: f=x*y^2+x^2*y*z-y*z. Set u=z-y, v=x, w=y. 
s1=v^2; s2=(1+u+s1)^2; s3=(u-1-s2)^2; s4=u^2.
A=1-v-s1+s3+s4; B=-1+u-s2+s4; C=-1+u-v-s1-s2+s4.
s5=(w+B)^2; s6=(w+C+s5)^2; output A+s6.

Atlas #29: f=y^2*z+x*z^2-x^2*z+x^2*y, degree three. In original coordinates:
s1=y^2; s2=x^2; s3=(1-y-s1+s2)^2; s4=z^2;
s5=(x+s4)^2; s6=(z+s1-s2)^2;
output -1+s1-s2+s3-s4-s5-s6.
Both explicit circuits independently verified for all 27 inputs. Low-degree JSON includes all polynomial terms, truth tables, plane-normal costs, weighted sizes, and all 24 witnesses.

## 5. New exact general theorem: degree wall + point indicator
For a program with k squares, introduce symbols t_j that stand for actual computed square values. On every input, each t_j is 0 or 1 and satisfies t_j^a=t_j for every positive integer a. Begin with the affine output, a polynomial of degree at most 1 in original variables and t_j. Eliminate t_k,t_(k-1),...,t_1 in descending order, multilinearizing all remaining t-symbols before each step (valid pointwise by idempotence). Each monomial contains at most one factor t_j, which is replaced by the square of an affine expression in earlier symbols and inputs. Total degree increases by at most 1. Multilinearization and reduction x_i^3=x_i never increase degree. After k eliminations, the unique reduced polynomial of f has total degree <=k+1. Thus every explicit f of reduced degree d requires at least d-1 squares.

For a point p, delta_p(x)=prod_i (1-(x_i-p_i)^2) has total reduced degree 2n, so requires >=2n-1 squares. To achieve that bound calculate all n deviation squares q_i=(x_i-p_i)^2, then fold the q_i with (a+b)^2, which is Boolean OR on {0,1} in F3. Complement at the end. Exactly n+(n-1)=2n-1 squares. For every n>=1 and every p, C_square(delta_p)=2n-1. Phase-oracle interpretation is not a quantum circuit-resource equivalence.

Consequences: fixed-degree obstruction is strictly stronger than the previously demonstrated degree bounds for k<=4, extends to arbitrary n, and certifies an explicit infinite family. It remains linear and does not yield a superpolynomial lower bound on an explicit family.

## 6. Lean / certificate boundary
PrimeATTAFormalDraft.lean targets Lean 4 with Mathlib. It contains explicit definitions Circuit, Computes, Universal, ExactUniversal, square/absorption/zero-bias lemmas, small exact integer inequalities, two directly replayable Atlas circuits, cost recurrence, and conditional interfaces CountCoverage, SplitCoverage, exactThreeOfCertificates. It has no admitted proof terms or user-declared axioms. The finite numerical inequalities use native_decide, with its native evaluator trust caveat. This file is uncompiled: no Lean, Lake, or Mathlib toolchain is installed here. Actual validation on the user's toolchain and formal proofs discharging the counting/cardinality, split-bank and orbit-certificate premises remain work. Do not mark these statements kernel-checked.

## 7. Further transfers: what follows and what does not
For the earlier cross-field proposals:
- Optical 3-PSK identity |1-exp(2*pi*i*M/3)|^2/3=M^2 is exact at the trit phases. It does not establish one component per gate in a physical chip: drivers, interferometer, reference, signal restoration, wiring, storage and noise matter. No physical design or commercial results claimed.
- Zero-bias replacement holds over any commutative ring under full affine skip connections; not arbitrary fixed architectures. Other activation families need separate analysis.
- General multiplication over GF(3) can be realized with two squares, ab=(a+b)^2-(a-b)^2. With individual squares already available, one extra square suffices. Multiplicative complexity M(f) and square complexity S(f) obey M(f)<=S(f)<=2M(f); they are not identical. An F3 square is one multiplicative R1CS relation, but field embeddings/encoding and implementation overhead may not be free.
- Three biallelic diploid loci give 27 genotype labels; the mapping says nothing alone about phenotype, fitness, or causal interaction. Slice rank and circuit complexity require a separately proved reduction to compare.
- Prize rules, novelty/patent status, and bounties are separate matters. No expectation of payment or percentage completion of a Millennium Prize problem is warranted.

## Reproduce
Python 3.10+, NumPy. From the extracted folder:
```
python prime_atta_bounds.py
OPENBLAS_NUM_THREADS=1 python r4_compiler.py --samples 128 --charts 64
OPENBLAS_NUM_THREADS=1 python r4_compiler.py --samples 32 --charts 512 --out r4_deep_audit.json --witness-out r4_deep_witnesses.json
python replay_r4_witnesses.py
OPENBLAS_NUM_THREADS=1 python r3_low_degree_audit.py
OPENBLAS_NUM_THREADS=1 python replay_r3_six.py
```
For the complete R3 lower-bound regeneration, see PRIME_ATTA_R3_EXACT_SIX.md. Lookup arrays are regenerated, not shipped (large); source, compressed unit certificates, and saved explicit witnesses are included. Generate r3_five_tree.pkl using the included tree script rather than loading an external pickle. The Lean file requires an existing Mathlib project: lake env lean PrimeATTAFormalDraft.lean.

The research is stateless, offline, and does not modify the live Matrix or EDEN runtime.

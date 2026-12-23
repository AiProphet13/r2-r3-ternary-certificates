# Nonlinear dimension, square-gate complexity, and tensor-rank obstructions over GF(3)
**Research manuscript draft — PRIME–ATTA / EDEN, 2026-12-19**  
Status: self-contained mathematical arguments plus reproducible computer-assisted three-input census. Not peer reviewed, not Lean-kernel verified, not a claim of novelty or of an advance resolving P versus NP.

## Abstract
Consider finite-field functions f:F3^n→F3 computed by unrestricted affine readouts and nonlinear square gates. We relate minimum square count S(f) to the dimension of the subspace of input directions with constant translation difference. This yields an exact dimensional quotient, a square-gate lower bound, the exact square complexity of every quadratic form, and a further obstruction when the number of gates equals nonlinear dimension. In particular the diagonal quadratic family has unbounded square complexity at fixed reduced degree and fixed slice rank. We also provide an exact count of functions by nonlinear dimension using Gaussian binomial inversion. An existing complete three-input affine-orbit certificate gives 167,266 classes and exact complexity for all 3^27 functions. The diagnostic distinguishes functions of identical degree, slice rank, ordinary CP rank, flattening ranks, nonlinear dimension, and the last-square obstruction, yet different exact square costs. The computational results are external certificates, not formal proofs in Lean.

## 1. Model and terminology
Write S(f) for the smallest k for which f is an affine readout of x_1,…,x_n and s_1,…,s_k, with s_j the square of an arbitrary affine combination of x and earlier squares. Write R(n)=max_f S(f). Affine operations are free in this abstract model; not electrical components or runtime. Reduced polynomial exponents are 0,1,2. The affine-output quotient and invertible affine input changes preserve S. The output sign also preserves S.

The translation difference is Δ_h f(x)=f(x+h)-f(x). Define
K(f)={h: Δ_h f is constant as a function of x}, and d_nl(f)=n-dim K(f).
This is an analogue of linear-structure/dimension invariants used in Boolean multiplicative complexity. In particular, Çalık, Turan and Peralta (2020) use a Boolean dimension lower bound of ceil(dim(f)/2) for AND gates. In contrast, a square gate here has only one affine input. Terminological and literature priority are not claimed.

## 2. Lawful quotient theorem
K(f) is a linear subspace. If Δ_h f=c_h and Δ_k f=c_k, the telescoping identity Δ_(h+k) f=Δ_h f(x+k)+Δ_k f(x) gives c_(h+k)=c_h+c_k; scalar closure follows. Thus h↦c_h is linear on K. Extend it to a linear form ℓ on the full input space. Then f-ℓ is constant along K cosets.

Choose a complementary subspace and identify the quotient with F3^d, d=d_nl(f). The reduced function g satisfies f(x)=ℓ(x)+g(π(x)) for a linear surjection π, and has no nonzero constant-difference directions. By restriction to a complementary section and by composing with the free linear map π,
**S(f)=S(g)**. Also d_nl is invariant under affine input changes, output sign, and free affine output additions.

## 3. Nonlinear dimension lower bound
In any k-gate circuit, write s_j=(ℓ_j(x)+b_j+Σ_{i<j}a_ji s_i)^2, with ℓ_j linear in the original inputs. For h in the joint kernel of ℓ_1,…,ℓ_k, each gate value is translation-invariant by induction. The output's change is only its free affine output difference, hence constant. Consequently ker L⊂K(f), where L has at most k rows. Therefore
**S(f)≥d_nl(f)**.
This proof does not require zero bias. For general multiplication gates there are two original-input linear forms per gate, so the same argument yields only M(f)≥ceil(d_nl(f)/2). In GF(3), M(f)≤S(f)≤2M(f), since ab=(a+b)^2-(a-b)^2.

## 4. Exact quadratic complexity and fixed-degree separation
For f=x^T A x+ℓ(x)+c with symmetric A, Δ_h f(x)=2x^T Ah+h^T Ah+ℓ(h). Since 2 is invertible, K(f)=ker A, so S(f)≥rank A. A symmetric form over F3 diagonalizes by congruence into rank A nonzero one-dimensional forms. Each costs one square; the signs and coordinate changes are free. Hence
**S(f)=rank_F3(A)**.

For Q_n=Σ_i x_i^2, S(Q_n)=n for every n≥1. For n≥2 its reduced degree is 2 and its slice rank is exactly 2. Indeed across every axis flattening, the row at coordinate 0 is the nonconstant function Σ of the other squares; the rows at ±1 are that function plus 1. They span exactly two dimensions. Thus no single slice suffices; any same-axis flattening gives a two-slice decomposition.

This supplies an explicit family with fixed degree, fixed slice rank and growing exact square complexity. It is linear, not superpolynomial, so it is not a lower-bound separation of P and NP. In another direction the already proven degree wall deg(f)≤S(f)+1 follows by eliminating the idempotent square variables from the affine output in descending order; each substitution raises degree by at most one. Point indicators have exact square cost 2n-1 and slice rank 1.

## 5. Last-square obstruction
Suppose d=d_nl(f)>0 and S(f)=d. The d primary input forms in the d gates must be independent, since their joint kernel is contained in K(f) of codimension d. Select h annihilating the first d-1 forms but with ℓ_d(h)=1. The earlier squares are unchanged under translation by h. The final square changes from M^2 to (M+1)^2 and then (M+2)^2. The nonzero output coefficient λ of this square gives Δ_h^2 f=2λ, a nonzero constant. λ cannot vanish in a minimal circuit.

Therefore if **no** direction has nonzero constant second translation difference, S(f)≥d+1 (for d>0). Together with the degree wall this gives max(0,deg(f)-1,d+1) in that case, and max(0,deg(f)-1,d) otherwise. This is a necessary condition, not a complete characterization.

For xyz, d=3, no nonzero constant second difference exists, so S≥4. Two squares for xy and two for multiplying by z give equality. For xy^2, d=2 and the same obstruction gives S≥3; computing y² and then multiplying by x in two squares achieves equality.

## 6. Exact nonlinear-dimension counts
Let F(n)=3^(3^n-n-1), the number of quotient functions modulo affine output, and a_s the number of full-nonlinear-dimension functions in the s-dimensional quotient. For each K of codimension s, the quotient theorem identifies radical-exactly-K functions modulo affine output with those a_s functions on the quotient.
F(n)=Σ_(s=0..n) [n choose s]_3 a_s,
where brackets denote the Gaussian binomial. Thus a_n=F(n)-Σ_(s<n)[n choose s]_3 a_s. Actual functions of nonlinear dimension s in n variables: 3^(n+1)[n choose s]_3 a_s.

Independent calculation in f3_radical_census.py reproduces all three-input atlas weights:
| nonlinear dimension | actual functions |
|--:|--:|
|0|81|
|1|2,106|
|2|758,160|
|3|7,625,596,724,640|
Total 7,625,597,484,987. All 729 quadratic quotient functions were independently classified by symmetric matrix rank and exact atlas cost, with histogram 1,26,234,468 at costs 0,1,2,3.

## 7. Exact slice and tensor rank diagnostic
Slice rank is the minimum number of vector-times-remaining-tensor slices. The min axis-flattening rank is an **upper**, not a lower, bound. A single slice has an axis rank of 1. In 3×3×3 dimensions the maximum slice rank is at most 3.

For slice rank <=2, both slices either use one mode (flattening rank <=2) or two modes i,j. In the cross-mode case, a decomposition T∈U⊗V_j⊗V_k+V_i⊗W⊗V_k, with lines U,W, exists iff the image under the quotient maps annihilating U and W is zero. Each line is one of 13 projective points. This follows by choosing bases with U,W as first axes: precisely the block away from both axes must vanish. Compute a 2×3 annihilator K for U; the contracted tensor is a single j slice iff its j-flattening rank is <=1. The direct double-annihilator test verifies the optimized check. No limited slice peeling or random sampling is used to assert exact rank.

Ordinary CP rank: in a chosen mode, the flattening determines a matrix slice space W of dimension q. CP rank is the minimum dimension of a rank-one-matrix-generated space containing W: a tensor decomposition supplies such a span, and a rank-one basis of a containing space supplies a decomposition via slice coefficients. There are exactly 13²=169 projective rank-one 3×3 matrices. Project them modulo W. For CP rank d, suffice to test all d-q dimensional quotient subspaces generated by projected dictionary points. A group of projected points in such a space gives all possible rank-one matrices in its lift. If their span has rank d then it contains W. Smaller d are excluded first. For this benchmark the script searches quotient dimensions 1,2 and (when q=3) 3; remaining lower/upper intervals are allowed if unresolved. Every one of the 219 target tensors was resolved at rank <=6, with distribution 0:1, 1:7, 2:2, 3:5, 4:49, 5:153, 6:2. This is not a proof of a universal 3×3×3 CP-rank ceiling.

Ranks depend on the chosen coordinate tensor factorization; arbitrary GL input mixing and affine output addition need not preserve them. Only degree, nonlinear dimension, last-square obstruction and circuit cost are used as affine-orbit invariants. Do not weight canonical-representative slice ranks by orbit weights as if they applied to every member of the orbit.

## 8. Reproducible computational results
The complete externally certified atlas is used to identify targets through exact high/low coefficient stabilizer-chain transporters. It gives exact S, not an estimate. The composed transporter is checked for affine bijectivity and quotient membership and an actual gate program is independently replayed. Bounded beam uses exact span membership, complete RREF signatures, and only the selected sparse input candidate forms; no bounded search miss can prove a lower bound.

219 functions (19 named, 200 deterministic random). 200 random: cost 4:1, 5:178, 6:21; all 200 have slice rank 3. Beam outcomes 11 optimal, 4 suboptimal, 204 misses recovered from the atlas (all 200 random miss). Named single-square comparator misses 15/19; improved span/RREF beam misses 4/19. Beam changes include scoring and deduplication, so this is not an isolated single-change ablation. 5,913 target entries plus 3,456 entries from 128 transformed equivalents were replayed. Extra 7 exact-six triple-fold and 16 parallel-fold cases replayed. No R>6 inferred. Timing 13.14 s for original benchmark in this environment, not a universal time guarantee.

| Function | Degree | Slice rank | Exact CP rank | Square count |
|---|---:|---:|---:|---:|
|xy|2|1|1|2|
|Σ x_i² (3 variables)|2|2|3|3|
|xy²|3|1|1|3|
|xyz|3|1|1|4|
|Atlas #29|3|3|4|6|
|Atlas #259|4|2|2|6|
|origin point indicator|6|1|1|5|
|x²y²+y²z²+z²x²|4|2|3|4|
|1-(x+y+z)²|2|3|5|1|
|distinct arithmetic-progression indicator|4|3|4|3|

Note the all-distinct AP indicator is (x-y)²[1-(x+y+z)²] over F3. It is not the same as a cap set. The symmetric quartic is cost 4, not the asserted cost 6 in the supplied draft.

On every orbit representative, the enhanced lower bound never exceeds the exact atlas cost. It is tight on 100,137 orbits (4,531,805,404,551 actual functions). The last-square test strengthens the max(degree−1,d_nl) bound for 2,530 orbits representing 90,935,136,324 actual functions. Independent slice-rank checks: 256 atlas reps + 256 constructed rank<=2 tensors, of which 177 had all three flattenings rank 3. This validates the cross-mode trap. Canonical-coordinate slice rank counts: 0:1, 1:106, 2:16,254, 3:150,905.

## 9. Matched invariants, differing exact cost
- Atlas #153, f=-z²+y²z+x²z+x²y², versus #259, f=xy²+x²yz-yz. Both degree 4, slice rank 2, nonlinear dimension 3. Exact costs 3 vs 6.
- More controlled pair: #34, f=xz+x²y², versus #259. Both degree 4, flattening ranks (2,2,2), slice rank 2, CP rank 2, nonlinear dimension 3, no nonzero constant second difference. Structural lower bound 4 for both, actual square count 4 vs 6. Each is a sum of two fully separable tensors; flattening rank 2 proves exact CP and slice rank 2 (all flattenings rank 2, so slice rank not 1). #34's four-square witness and #259's six-square witness appear in f3_matched_pairs.json, independently replayed.
- #5189 and #2945: both degree 5, flattenings (1,2,2), slice rank 1, CP rank 2, nonlinear dimension 3, no nonzero constant second difference, lower bound 4. Exact costs 4 vs 6.

These matched pairs show the tested invariants do not completely determine circuit complexity. They do not imply arbitrary asymptotic superpolynomial separations. Structural differences beyond these metrics remain the research target.

## 10. Separate physics negative result
z3_transfer_echo.py tests a 1+1-dimensional, periodic, pure Z3 gauge toy model in temporal gauge on L spatial links. Per-link Wilson weight W_ab proportional to exp(beta cos(2π(a-b)/3)); normalized eigenvalues 1,r,r, where r=(1-exp(-3beta/2))/(1+2exp(-3beta/2)). On a spatial ring the gauge-invariant subspace consists of functions of total holonomy H=Σ link labels mod 3 (dimension 3). The product transfer matrix preserves that subspace and restricts to eigenvalues 1,r^L,r^L. Hence dimensionless gap Δ_lat=-L log r and D_T=P T* (I-P) T P=0 exactly. At fixed L, Δ_lat tends to zero as beta tends to infinity despite zero echo. Numerical tests 28 gauge-preserving and 16 deliberately symmetry-breaking cases (44 total) give max unbroken leakage norm 8.27e-31 (roundoff) and strictly positive leakage in each broken case. For L=3, beta=0.2 gap 6.7774, beta=16 gap 3.3976e-10. This disproves any claim that invariance alone implies a positive uniform gap; it is not evidence of continuum SU(3) mass-gap existence. Broken cases use compressed eigenvalues as diagnostics, not invariant-sector spectra.

## 11. Scope, literature, and remaining work
- Literature context, not a priority claim: T. Tao and W. Sawin, “Notes on the slice rank of tensors” (2016), https://terrytao.wordpress.com/2016/08/24/notes-on-the-slice-rank-of-tensors/ .
- Ç. Çalık, M. S. Turan and R. C. Peralta, “Boolean Functions with Multiplicative Complexity 3 and 4,” Cryptography and Communications (2020), DOI 10.1007/s12095-020-00445-z. NIST description: https://www.nist.gov/publications/boolean-functions-multiplicative-complexity-3-and-4 .
- Full three-input proof certificate is included separately (PRIME_ATTA_R3_EXACT_SIX.md). It is a finite computational certificate, not presently a Lean proof. The proof of the dimension and quadratic theorem is elementary and general, but an exhaustive novelty review and peer review remain.
- The exact finite census, all-n dimension and degree lower bounds, and the preceding Theta(3^(n/2)) worst-case argument do not separate P and NP. In particular the counting bound concerns arbitrary truth tables, and the explicit quadratic family is linear-complexity.

## Reproduction
Python 3.10+, NumPy. Extract into an empty directory, set OPENBLAS_NUM_THREADS=1 if desired. The large indices are regenerable scratch arrays (not shipped). Run:
python r3_function_lookup.py
python f3_complexity_probe.py --random 200 --beam 24
python f3_invariant_audit.py
python f3_radical_census.py
python f3_cp_rank_audit.py
python f3_matched_pairs.py
python z3_transfer_echo.py

All source is a research lab artifact, not installed in the live EDEN/Matrix runtime.

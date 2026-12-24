# Exact R(2) = 3 and R(3) = 6 ternary complexity pack

R(n) = the fewest GF(3) squaring gates that compute ANY function of n ternary inputs, where affine combinations of the inputs and of earlier gate outputs are free and each squaring costs one gate.

Source: two packs made on 2026-12-19/20 during AI-assisted sessions (PRIME-ATTA):
- `PRIME_ATTA_Nonlinear_Dimension_Research_Pack.zip` (5.4 MB): the R(3) pack. Its 51 files are in `r3-pack/`, byte for byte as shipped.
- `PRIME_ATTA_R4_Three_Track_Audit.zip` (5.4 MB): the same R(3) files plus `prime_atta_bounds.py` (counting bounds). The three files I needed are in `r2-and-bounds/`.
Start with `r3-pack/PRIME_ATTA_R3_EXACT_SIX.md` (the result) and `r3-pack/PRIME_ATTA_R3_SIX_CERTIFICATE.md`.

> **Note on R(4) (added 2026-12-23).** Two of the shipped files are older than the current R(4) bound. `r2-and-bounds/PRIME_ATTA_R4_THREE_TRACK_AUDIT.md` (written 2026-12-19) says 10 <= R(4) <= 16 and that its Lean draft "has NOT been compiled", and `r2-and-bounds/prime_atta_bounds.py` asserts the construction upper bound 16 for n = 4 (line 26). Both are byte-for-byte copies and are left as they were. Since then a separate Lean 4 proof that R(4) <= 15 has been checked by the Lean kernel: see the sibling repository [r4-le-15-lean4](https://github.com/AiProphet13/r4-le-15-lean4). The lower bound 10 is still only the counting argument in `prime_atta_bounds.py`: it shows that some function of 4 inputs needs 10 squarings, not which, and it is not in Lean. So read the current range as 10 <= R(4) <= 15, and read the "16" in the copied files as the older figure. The results below, R(2) = 3 and R(3) = 6, do not depend on it.

## The result as the pack states it (exact cost breakdown of all 3^27 three-input functions)

| Fewest squares | Affine orbits | Functions |
|---:|---:|---:|
| 0 | 1 | 81 |
| 1 | 1 | 2,106 |
| 2 | 3 | 170,586 |
| 3 | 18 | 33,036,822 |
| 4 | 866 | 17,337,735,558 |
| 5 | 153,074 | 6,982,369,862,994 |
| 6 | **13,303** | **625,856,676,840** |
| Total | 167,266 | 7,625,597,484,987 = 3^27 |

I checked the arithmetic: the orbit counts add up to 167,266, the function counts add up to exactly 3^27, and 153,963 (rows 0 to 5) + 13,303 = 167,266. R(2) = 3: costs 0, 1, 2, 3 for 27, 216, 4,374 and 15,066 of the 19,683 two-input functions.

## I re-ran everything on this PC (2026-12-22, Python 3.12 + numpy, each run inside a time and memory cap)

| Script | What it does | Result here | Seconds |
|---|---|---|---|
| `r3_affine_orbits.py` | the census: 167,266 orbit representatives of all 3^27 functions | same counts and weights; the regenerated arrays are identical to the shipped ones | 6.2 |
| `r3_function_lookup.py` | lookup table over the census | PASS (59,049 high signatures, 25,509,168 table entries, 167,266 weights reconciled) | 11.7 |
| `r3_five_tree.py`, `r3_five_decider.py` | the complete five-square search | same output, 13,303 orbits not reached with 5 squares | 1.5, 10.8 |
| `replay_r3_five.py` | replays explicit programs for the 5-square orbits | PASS: 153,963 orbits, 4,157,001 truth-table entries | 6.4 |
| `r3_five_raw_crosscheck.py` | second route to the same exclusion | PASS: 23,107,113 candidate outputs tested; covered 153,963; uncovered 13,303 | 7.1 |
| `replay_r3_six.py` | replays a 6-square program for every orbit | PASS: 167,266 representative circuits, 4,516,182 truth-table entries, maximum 6 squares | 10.5 |
| `prime_atta_bounds.py` | counting lower bounds | same table | 0.1 |
| `r2_independent_by_claude.py` | MY OWN from-scratch exhaustive search of R(2), no pack code | R(2) = 3; histogram 27 / 216 / 4,374 / 15,066 | 1 |

(The R(2) table in the packs is only text in `PRIME_ATTA_Turnaround_Review.md`; no pack script computes it, so I wrote one.) Raw outputs are in `my-rerun-logs/`.

## What this is and is not

- A computer-assisted finite proof by the pack's own scripts. My re-run shows they give the same numbers, and the five-square search was regenerated from scratch. Only R(2) was independently re-implemented (by me). R(3) = 6 was not re-implemented independently.
- Not a Lean proof (the pack says so itself). Whether R(3) = 6 is a new result was not checked.
- The lab Matrix A7 already carries these as certs `r2_exact` and `r3_upper6`.

# Code-family example library `families/`

A set of **executable example scripts** that show how a family of QEC codes is specified by four axes — **group family / stabilizer / protograph shape / local terms**. They cover the hierarchy of constructions this project is built around:

```
Balanced Product (BP)  ⊃  Lifted Product (LP)  ⊃  Bivariate Bicycle (BB)
```

The scripts serve as **seed examples (few-shot)** for AI-driven code search: each file is a
`Σ_BP` recipe (the four-axis code-family specification used by the search framework in `bp_search/`)
plus a `generate(t)` that implements it faithfully. The concrete BB / LP instances are taken from the SCE paper
(arXiv:2606.24808; text in `../refs/extracted_text/2606.24808v1.txt` after running `refs/fetch_refs.py` and `refs/extract_pdfs.py`). The paper has **no BP examples**,
so the BP families here were constructed by us with the coset-orbit balanced product (see `toolkit.py`) and verified numerically.

---

## The four axes of a code family (= the `SPEC` dict)

The `SPEC` dict at the top of each script pins a code family down completely, one entry per axis:

| Axis | Meaning | In `SPEC` | Examples |
|---|---|---|---|
| 1. **group family** | finite group family `H(t)` | `group_family`, `valid_t` | `Dic_m`, `Z_3 × Z_t`, `S_N` |
| 2. **stabilizer** | subgroup `K ≤ H` (point stabilizer of the coset action) — **the extra knob BP has over LP** | `stabilizer_K` | `{e}` (= LP/BB), `{e,f}`, `S_a × S_{N-a}` |
| 3. **protograph shape** | protograph shape `(mA×nA), (mB×nB)` | `shape` | `1×1` (BB), `3×4`, `2×3` |
| 4. **local terms** | the local term in each cell of `A, B` (group-algebra / double-coset elements, F₂ sums allowed) | `local_terms` + `generate()` | `r^10 s`, `a+c`, double-coset representatives |

The `generate(t) -> (Hx, Hz)` below `SPEC` is the executable implementation of that recipe. For the skeleton see
[`_template.py`](_template.py) (copy it to start a new family).

---

## The three tiers & when BP degenerates to LP

- **BB** = an LP over the abelian group `Z_l × Z_m` with a `1×1` protograph. See [`bb_bivariate.py`](bb_bivariate.py) (which also verifies that BB = abelian 1×1 LP with identical parameters).
- **LP** = general finite group, general shape, `K = {e}`. Commutation of the left and right regular representations guarantees `Hx Hzᵀ = 0`.
- **BP** = coset-orbit balanced product: expand `A, B` H-equivariantly over the coset set `H/K` → hypergraph product → quotient by the diagonal H-action (coinvariants). Block length `n = (nA·nB + mA·mB)·|K\H/K|`.

**Degeneracy criterion** (`toolkit.degenerates_to_LP`): a single-`K` BP genuinely goes beyond LP only when
**`H` is non-abelian and `K` is non-normal**; otherwise (`K` normal, or `H` abelian) it is equivalent to an LP over some quotient group.
At `K = {e}`, `balanced_product` is the lifted product (the free-action special case): **for abelian groups it agrees bit-for-bit with the package's `lifted_product`**; for non-abelian groups it is a lifted product under a particular left/right regular-representation convention, so `k` may differ from the package's convention (just as swapping A↔B can change `k`), but both are valid CSS codes. See [`bp_degenerations.py`](bp_degenerations.py).

---

## Files

| File | Tier | Group family / stabilizer | Shape | Example `[[n,k]]` | Source |
|---|---|---|---|---|---|
| [`bb_bivariate.py`](bb_bivariate.py) | BB | `Z_l × Z_m` / `{e}` | 1×1 | `[[72,12,6]]`, `[[144,12,12]]`, `[[288,12,18]]` | Bravyi 2024 |
| [`bb_ibm_discovered.py`](bb_ibm_discovered.py) | BB | `Z_l × Z_m` / `{e}` | 1×1 | `[[288,16,12]]`, `[[144,8,12]]`, `[[288,50,8]]` | IBM 2606.02418 |
| [`lp_cyclic_product.py`](lp_cyclic_product.py) | LP | `Z_3 × Z_t` / `{e}` | 3×4 | family `[[375,29]]…`; `R3EliteP01 [[1500,81]]` | SCE paper §S7 |
| [`lp_expander.py`](lp_expander.py) | LP | `Z_q` / `{e}` (expander ⊗ repetition code) | rep×3×2 | `[[65,3,3]]`, `[[105,3,3]]` | BE 2012.09271 (finite instance) |
| [`lp_double_expander.py`](lp_double_expander.py) | LP | `D_m`/`Dic_m` / `{e}` (**both A and B are expanders**) | Tanner×Tanner | `[[50,18,3]]…[[80,24,3]]` (d=3 by MILP) | PK 2111.03654 (finite instance) |
| [`bp_double_expander.py`](bp_double_expander.py) | **BP** | `D_m` / `{e,f}` (non-normal, **two expanders**) | Tanner×Tanner | `D_9→[[25,9,2]]` (beyond-LP) | PK 2111.03654 + non-normal K |
| [`bp_psl.py`](bp_psl.py) | **BP** | `PSL(2,q)` (LPS simple group, prime powers included) / non-normal K + expander | Tanner×Tanner | `PSL(2,5)→[[104,12,4]]`, `PSL(2,7)→[[78,10,4]]` (wt5) | LPS group + non-normal K + expander (full combination) |
| [`bp_expander.py`](bp_expander.py) | **BP** | `D_m` / `{e,f}` (non-normal, expander protograph) | rep×3×2 | `D_6 → [[20,3,2]]` | BE 2012.09271 + non-normal K |
| [`lp_dicyclic.py`](lp_dicyclic.py) | LP | `Dic_m` / `{e}` | 3×4 | family `[[300,31]]…`; `R3Elite01 [[1496,192]]` | SCE paper §S7 |
| [`lp_semidirect.py`](lp_semidirect.py) | LP | `(Z₂×Z₂)⋊Z_t` / `{e}` | 3×5 | family `[[272,32]]…`; `DemoL3Child [[1360,160]]` | SCE paper, Level 3 |
| [`bp_dihedral_reflection.py`](bp_dihedral_reflection.py) | **BP** | `D_m` / `{e,f}` (non-normal) | 2×3 | `[[39,10]]`, `[[52,17]]`, `[[65,22]]` | own construction |
| [`bp_symmetric_young.py`](bp_symmetric_young.py) | **BP** | `S_N` / `S_a×S_{N-a}` (non-normal) | 2×2 | `[[24,8]]` | own construction (Young subgroup) |
| [`bp_degenerations.py`](bp_degenerations.py) | BP reference | `D_6, Z_6` / four choices of `K` | 2×2 | `K={e}→[[96,8]]` etc. | demonstration of the degeneracy criterion |
| [`toolkit.py`](toolkit.py) | construction layer | — | — | — | reuses `qec_score` + adds groups/BP |
| [`expander.py`](expander.py) | construction layer | — | — | — | finite Tanner/expander codes on Cayley graphs → F₂[G] protographs |
| [`_template.py`](_template.py) | template | — | — | — | skeleton for a new family |

Instances transcribed verbatim from the paper and **reproduced exactly**: `R1Elite01 [[1428,186]]`, `R1Elite02 [[1496,198]]`,
`R3EliteP01 [[1500,81]]`, `R3Elite01 [[1496,192]]`, `R3Elite02 [[1496,198]]`, `DemoL3Child [[1360,160]]`.

**Additional motifs:**
- **New IBM codes** (`bb_ibm_discovered.py`): CSS BB codes found by LLM-driven search in arXiv:2606.02418 (including weight-8 / mixed-monomial ones), built from the polynomials of its Table III.
- **Expander protographs** (`expander.py` + `lp_expander.py` + `bp_expander.py`): the **Sipser–Spielman Tanner/expander codes** of the Breuckmann–Eberhardt balanced product (arXiv:2012.09271) frozen into finite instances and used as small protograph matrices, i.e. `C(Cay(G,S), L)` (bits on the edges of a Cayley graph, a local code `L` at each vertex), then combined with a **repetition code** by LP/BP. `expander.py` verifies that the folded protograph equals the explicit Tanner matrix.
- **Product of two expanders** (`lp_double_expander.py`): the Panteleev–Kalachev (arXiv:2111.03654) construction `A ⊗_G B*` of asymptotically good codes — **both A and B** are Tanner/expander codes on the same Cayley graph with different local codes, and the group **must be non-abelian** (an abelian group suppresses the distance). The finite instances still have high rate at `d=3` (`D_5→[[50,18,3]]` proven by MILP, `Dic_4→[[80,24,3]]`), plus beyond-LP variants with a non-normal K. These are the best of all the expander examples.
  > At finite size the distance is modest (`d=2~3`); genuinely asymptotically good codes (`d~Θ(n)`) need growing non-abelian LPS expanders.
- **BP over LPS groups (full combination)** (`bp_psl.py`): the group is **`PSL(2,F_q)`** itself, the group of the LPS Ramanujan graphs. For `q≥5` it is **simple**: it has no non-trivial proper normal subgroup ⟹ **every non-trivial proper subgroup is non-normal** ⟹ any non-trivial K gives a genuine BP (abelian groups are the opposite extreme: every subgroup is normal ⟹ always degenerates to LP). `toolkit.psl2(q)` (**supports prime powers** q, `F_q=F_p[x]/(f)`, e.g. PSL(2,8) of order 504 and PSL(2,9) of order 360) + non-normal K + Tanner/expander codes on Cay(PSL,S). Examples: `PSL(2,5)→[[104,12,4]]` (wt13) and `PSL(2,7)→[[78,10,4]]` (**wt5**). At finite size d is still small (d~Θ(n) needs \|G\|→∞).

> Note: `(Z₂×Z₂)⋊Z_t` requires **even t** (only then is `swap^t = id` and the product a group); the paper uses `t=10`.
> Hand-picked example codes usually have poor distance (e.g. `[[39,10]]` above has distance only 1) — which is exactly SCE's motivation: **good large codes are practically impossible to find by hand and require search**. These scripts show *how to specify a code family*, not *ready-tuned good codes*.

---

## How to run

**Self-check** (construct + verify `Hx Hzᵀ=0` + print `[[n,k]]`, takes seconds):

```bash
# use the project environment's python (environment.yml at the repository root)
python families/bp_dihedral_reflection.py
# run the construction-layer self-test first: BP(K={e}) ≡ LP, and a non-normal K gives a valid beyond-LP code
python families/toolkit.py
```

**Scoring**: inside a search, every family program is checked and scored by the fixed evaluator
(`bp_search/evaluator.py`, which calls `qec_score.score_css_code`); exact duplicates can be checked
with `python run_dedup.py`.

---

## Conventions

- **Local terms = lists of group-element indices** (an F₂ sum); `[]` is the zero entry. In BP these indices are **double-coset representatives**. This is exactly the convention of `qec_score/lifted_product.py`.
- `generate(t)` returns only `(Hx, Hz)` (`uint8`); evaluation looks only at the matrices and never reads the text (the framework's core invariant).
- The construction code is concentrated in [`toolkit.py`](toolkit.py): it reuses the verified
  `Group / lifted_product / bivariate_bicycle / gf2` from `qec_score` and only adds the group families
  `symmetric_group`, `semidirect_product_v4` and `psl2`, plus the coset / `balanced_product` layer.

# Lee et al., SIAM J Sci Comput 2019

*A mixed finite element method for nearly incompressible multiple-network
poroelasticity.* [doi:10.1137/18M1182395](https://doi.org/10.1137/18M1182395) · CC BY

## The video

**Question:** *Can we simulate nearly incompressible tissue?*

1. **Monro, 1783:** "… the substance of the brain, like that of the other solids of our body, is nearly incompressible …"
2. **Question card**
3. **"With every heartbeat, the brain moves."** · the computed displacement over the second and third heartbeats on a cut through one hemisphere: the tissue in place, coloured by how far it moves, arrows ×200
4. **"For nearly incompressible tissue, the primal finite element method converges at a suboptimal rate."** · Table 1: rate 2 against the optimal 3
5. **"Introduce an additional field, the total pressure."** · eqs. (3.1)–(3.3)
6. **"The formulation is uniformly stable."** · the energy bound of Theorem 3.3 without sources, for any λ and storage coefficients, and the bound (3.13) on the total pressure
7. **"Checked by Lean."** · the energy bound as a Lean theorem
8. **"The total pressure formulation converges at the optimal rate."** · Table 2 added
9. **"Four fluid networks, four pressures."** · the extracellular, arterial, venous and capillary pressures over two heartbeats, in 3D on the brain cut through one hemisphere, the mesh faintly on it, one network after the other, each in its own colour on its own range
10. **Tools** and 11. **Paper**

29 s, 4:5.

## The carousel

The video cards, plus **"Same brain, two methods"** (the displacement of both formulations side by side; at the authors' point the primal one is about a third) and **"Checked against the paper"** (below) before the paper.

## Reproduce

```
MPET_PETSC_OPTIONS="-mat_mumps_icntl_22 1" doors/25-mpet-brain/run.sh MPET-4networks-colin27-totalpressure.py
MPET_MEM=8g MPET_PETSC_OPTIONS="-mat_mumps_icntl_22 1" doors/25-mpet-brain/run.sh MPET-4networks-colin27.py   # as published
mkdir -p doors/25-mpet-brain/logs
doors/25-mpet-brain/run_conv.sh test_mpetsolver_semidiscrete.py > doors/25-mpet-brain/logs/conv_standard.log
doors/25-mpet-brain/run_conv.sh test_mpettotalpressuresolver_semidiscrete.py > doors/25-mpet-brain/logs/conv_totalpressure.log
(cd doors/25-mpet-brain/lean && lake build)
doors/25-mpet-brain/make_video.sh
```

All on a workstation, serial: the convergence tests in about 2 min, the brain run as published in about 1.5 h.

## Checked against the paper

| | Ours | Paper |
|---|---|---|
| Convergence, displacement L² rates (primal / total pressure) | 2.09, 2.04, 2.03, 2.09 / 3.11, 3.06, 3.02, 3.01 | Tables 1 and 2: the same |
| Brain, unknowns (primal / total pressure) | 666,198 / 695,235 | the same |
| Brain, peak \|u\| over the third cycle at the authors' point x0 = (89.9, 108.9, 82.3) | 0.0028 mm (primal) vs 0.0083 mm (total pressure), ratio 0.34 | Fig. 4: about 0.002 vs 0.006 mm, "less than half" |

- At x0 our peaks are about 1.4 times Fig. 4's, with the same ratio; ours interpolate the saved vertex values linearly at x0.
- The published brain script prescribes the extracellular pressure as 3 + 2 sin(2πt) mmHg on the boundary (output folder `_pe_baseline3`); the paper's Sect. 6 gives 5 + 2 sin(2πt). The re-run keeps the script's value, so the extracellular pressure on the networks card runs from 1 to 5 mmHg.
- The primal method's script prints its errors to three decimals, so the chart rebuilds them from the first error and the printed rates (computed from the unrounded errors).
- **Lean** (`lean/`, Lean 4.36 / Mathlib, written for the calendar): `Transfer.lean` proves eq. (3.16), the transfer terms as a sum of squares; `Energy.lean` proves the energy bound of Theorem 3.3 without sources (`energy_decay`: E(t) ≤ E(0), the energy never grows), with the energy identity (3.15)–(3.17) behind it, in abstract inner product spaces; no `sorry`.
- Not checked by Lean: the source terms (Young, Poincaré, Lemma 3.2), the integrated dissipation in (3.11), the p0 bound (3.13), the Sobolev setting.
- The energy bound alone holds for the primal formulation too. What the total pressure adds is the bound (3.13) on p0, uniform in λ, and error estimates that hold uniformly in λ (Theorem 4.2).

## Code and data

- **Code:** [Zenodo 1215636](https://doi.org/10.5281/zenodo.1215636) (`mpet-robust-formulation-supplementary.tar.gz`, 2018-04-09); brain run `brain/MPET-4networks-colin27.py` (primal, then total pressure; T = 3 s, dt = 12.5 ms, ν = 0.4999, MUMPS)
- **`mpet` module:** Waterscapes (github.com/meg-simula/waterscapes; the Bitbucket link in the record is gone) at `5bbeb04` (2018-04-09, the record's date; GPL-3.0)
- **Environment:** `quay.io/fenicsproject/dev` pinned by digest (DOLFIN 2019.2.0.dev0), network off, 12 GB cap
- **Data:** the coarse Colin27 brain mesh (99,605 cells) that ships with the code
- **Changes to the published code:**
    - `patches/waterscapes-5bbeb04-reuse-factorization.patch` · 2 lines deleted: DOLFIN 2018.1 removed the `LUSolver` parameter `reuse_factorization`; PETSc still reuses the LU factors of the unchanged matrix
    - MUMPS out-of-core (`-mat_mumps_icntl_22 1`, exact) · in-core needs 12.0 GB and is killed at the cap; out-of-core peaks at 5.9 GB
    - `configs/MPET-4networks-colin27-totalpressure.py` · the script with only `formulation_types = ["total_pressure"]`
- **Runs** (workstation, serial; ~9 GB of temporary MUMPS files per run, ~8 GB of output per formulation; networks 1 extracellular/CSF, 2 arterial, 3 venous, 4 capillary):

| Run | Wall time | Peak memory |
|---|---|---|
| Convergence, primal / total pressure (`run_conv.sh`) | 115 / 32 s | 0.5 / 0.3 GB |
| Brain, total pressure, timing run (28 of 240 steps; factorisation 476 s, then ~10 s per step) | 15 min | 5.9 GB |
| Brain, as published (both formulations) | 83 min | 5.8 GB |

- **Video:** `make_video.sh` runs `extract_brain.py` (both formulations; the displacement and the four pressures over the second and third cycles) and `mpet_frames.py` (the moving brain, the convergence, the pressures, the comparison), then composes `video.yml` with `render/compose_door.py`

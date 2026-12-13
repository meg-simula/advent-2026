# Vinje et al., Fluids Barriers CNS 2023

*Human brain solute transport quantified by glymphatic MRI-informed biophysics
during sleep and sleep deprivation.* [doi:10.1186/s12987-023-00459-8](https://doi.org/10.1186/s12987-023-00459-8)

**Not a reproduction:** the paper used personal data, so this door shows
simulation scenarios with synthetic data informed by the paper, run with the
paper's two estimation codes, unchanged. Model computations only; no sleep
claims.

## The video

**Question:** *Two MR scans, 18 hours apart. Can we identify what happens in between?*

1. **"Two MR scans, 18 hours apart."** · the synthetic tracer at 6 and 24 h after injection on a horizontal cut of the paper's example brain; turbo on a square-root scale, so the low values deep in the tissue get their own colours
2. **Question card**
3. **"Does the tracer move by diffusion alone?"** · diffusion alone from the 6 h scan to 24 h beside the 24 h scan: "No." It leaves 37 % more tracer in the brain than the scan shows (mean 0.456 against 0.332)
4. **"Or does it diffuse faster, and is it cleared on the way?"** · the paper's model with diffusion α times faster and clearance r, and the fit to the scans at 6, 24 and 48 h
5. **"Optimising α and r to match the data."** · the prediction at each of the optimiser's 42 iterations beside the 24 h scan, the mismatch, α and r below; it ends at α 4.7 and r 0.0037/min, the data having been made with 3.5 and 0.0031/min
6. **"Or could there be convective flow?"** · the paper's model with extracellular diffusion and a flow φ, and the fit from the 6 h scan to the 24 h scan
7. **"Optimising the flow to match the data."** · from zero flow, slowly at first: the flow magnitude beside the prediction minus the 24 h scan on one fixed scale (±0.2), the mismatch falling from 24 % to 0.17 % by iteration 1,231; the flow averages 1.6 µm/min
8. **"Two explanations fit the same data."**
9. **"The paper used personal data. So this is not a reproduction of the paper, rather simulation scenarios with synthetic data informed by it."** · text card
10. **Tools**
11. **Paper**

The mismatch is the L2 distance of the prediction from the scans relative to
the scans' L2 norm (the α/r fit's objective is its square). About 43 s, 4:5.

## The carousel

The video cards. There is no check card against the paper's person-based
numbers.

## Reproduce

```
# eX3, one core each, in an Apptainer image of the Dockerfile (ex3/setup.sbatch)
sbatch -t 72:00:00 --export=ALL,CASE=ra,TRIM=1,ITER_K=48 ex3/run.sbatch   # the data, then the alpha/r fit (1 h steps)
sbatch -t 72:00:00 --export=ALL,CASE=flow ex3/run.sbatch        # the data, then the flow fit

# a workstation (Docker): the data, the predictions and the video; the fits'
# results in results/ra_final and results/flow_cal_iterates (iterations.csv,
# evals.txt: the iterates drawn, and their opt_phi_<evaluation>.h5)
./run.sh data_early --data-only --early
SCRIPT=forward_d2.py ./run.sh diff_alone diffusion --data /twin/results/data_early
SCRIPT=forward_d2.py ./run.sh ra_iters ra --data /twin/results/data_early --ra /twin/results/ra_final --check
SCRIPT=forward_d2.py ./run.sh flow_preds flow --data /twin/results/data_early \
    --phis /twin/results/flow_cal_iterates --evs 0,<the evaluations in evals.txt>
../../envs/knp-emi-cgx/bin/python frames_d3.py results/frames_d2 scans diffusion ra_iters flow_iters
../../envs/knp-emi-cgx/bin/python ../../render/compose_door.py video.yml results/video/50-4x5.mp4 4x5
```

`run.sbatch` with `CASE=test` writes the data only, for comparison with the
workstation; `CASE=evaluate` scores the last iterate of a stopped flow run.

## The synthetic data

The paper explains its tracer data in two ways (Abstract): an effective
diffusion 3.5 times the extracellular one with local clearance, or
extracellular diffusion with a flow. `twin.py` makes the data with the first,
as the paper's `optimal_ra.py --dti` writes it: diffusion 3.5 times faster in
grey matter, DTI in white matter, clearance 0.186/h (0.0031/min) everywhere,
and no flow.
One run from no tracer, the tracer at the brain's surface rising and falling,
g ∝ e^(−t/36 h) − e^(−t/4.5 h), with scans at 6, 24 and 48 h after injection.
The surface curve is calibrated (`calibrate.py`, seven runs) so that the
brain's total tracer matches the paper's measured amounts relative to 24 h:
0.92 and 0.53 at 6 and 48 h (paper 0.93 and 0.54). Noise-free, no blur.

## The fits

- **Faster diffusion and clearance:** the paper's `optimal_ra.py`, unchanged, through `fit_ra.py` (with `--trim-tape`, pyadjoint replays only what the objective depends on: the same evaluations, digit for digit), on the scans at 6, 24 and 48 h in 1 h steps, from α 1 and r 1e-7/s; L-BFGS-B, 42 iterations (51 evaluations). α speeds up diffusion in grey matter only, as in the paper's Methods. It finds α 4.66 and r 0.00369/min, against the data's 3.5 and 0.0031/min, most likely because between the scans the script interpolates the surface tracer linearly, while the data's rose and fell; the time stepping also differs. The mismatch goes from 46 % to 5.4 %.
- **Flow:** the paper's velocity identification (`compute_ocd_reduced`, unchanged) from the 6 h scan to the 24 h scan, with extracellular diffusion and the paper's middle regularisation (1e-4), through `twin.py`; L-BFGS-B from zero flow. The code's limit of 80 iterations (the paper's) is raised from outside (`twin.py --maxiter`); the fit was stopped at iteration 1,231. The data have no flow: the flow found is what this second explanation needs to match them. The flow's mean speed is 1.57 µm/min (volume mean; median 1.6, 90 % below 3.5).
- `twin.py --pair 24-48` runs the same flow fit from the 24 h scan to the 48 h scan.

The two mismatches are not comparable: the α/r fit matches three scans from injection with two numbers, the flow fit one scan from the 6 h scan with a field of about 690,000 values.

## Checks

- `forward_d2.py ra` reruns the α/r model at every iterate: the final iterate matches the script's own states (`finalstate.hdf`) to 1e-15, and every iterate's objective matches the fit's record to 1e-14 (relative).
- `forward_d2.py flow` reruns the flow model at the drawn iterates: at the last it matches `twin.py --evaluate-only` exactly.

## Code and data

- **Code:** [github.com/bzapf/braintransport](https://github.com/bzapf/braintransport) @ `870c7ee` (2024-01-02): `optimal_velocity/compute_ocd_reduced.py` and the α/r estimation `optimal_ra.py`
- **Environment:** the legacy FEniCS dev image (DOLFIN 2019.2.0.dev0, Python 3.6, pinned by digest) + `dolfin-adjoint==2019.1.0`, `scipy==1.5.4`, `nibabel==3.2.2` (`Dockerfile`; on eX3 as an Apptainer image), as the README's `quay.io/dolfinadjoint/pyadjoint:2019.1.0` can no longer be pulled
- **Data:** Zenodo 8036492 "Example meshes" (CC BY 4.0): `example_meshes/4/` (229,201 vertices, 1,085,103 cells; grey/white/brainstem; MD and DTI per cell); no tracer images, the scans are synthetic
- **Changes to the published code:** none to the numerics; the flow fit's iteration limit is raised from outside (`twin.py --maxiter`), and the image is rebuilt (above)
- **Runs:**

| Run | Where | Wall time | Cores | Peak memory |
|---|---|---|---|---|
| synthetic data, injection to 48 h | eX3 | 16 min | 1 | – |
| α/r fit, 42 iterations | eX3 | 6 h 12 min | 1 | 9.3 GB |
| flow fit, 1,231 iterations | eX3 | 23 h | 1 | – |
| α/r model at one iterate (`forward_d2.py ra`) | workstation | 1 min 48 s | 1 | 2.0 GB |

- **Video:** `frames_d3.py` makes the frames (the tracer drawn with `frames_d2.py`, the scene with `twin_frames.py`), then `render/compose_door.py` composes `video.yml`

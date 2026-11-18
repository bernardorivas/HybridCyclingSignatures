# Agent guidance

This file provides guidance to agents working in this repository.

## Project overview

Companion code for *Learning Cycling Signatures of Hybrid Systems*. The pipeline has two stages: learn a continuous latent representation of a hybrid system (rimless wheel, bouncing ball, compass-gait biped), then compute cycling signatures of the lifted trajectories with `CyclingSignatures.jl` (David Hien's Julia package, a git submodule). In the manuscript, Example 2 is the stable canonical compass gait (`chyll_v2/runs/compass_gait_phi007`) and Example 3 is the slope-dependent compass period-doubling study (`period_doubling/`). The Roessler system is an auxiliary continuous comparison, not a numbered example.

The parent folder (`hybrid-cycling-signatures/`, not in this repository) holds the manuscript clone, the status and roadmap notes, and an `AGENTS.md` with the project's working mode. **Do not compile LaTeX in this repository.**

## Subsystems

| Path | Status | Role |
|---|---|---|
| `chyll_v2/` | current | Self-contained reimplementation of Teng, Liu, Sreenath (ICML 2026): encoder, torchdiffeq latent field, decoder. Shares no code with `src/`. Its README has the training commands. |
| `chyll_v2/cycling_signature/` | current | Model to latent-lift CSV export, Julia signature runs, plots for rimless, bouncing ball and Example 2. `data/compass_gait_cascade_beta1/` is superseded; never cite it. |
| `period_doubling/` | current | Example 3 and Roessler: data generation, latent lifts with raw and untrained-encoder controls, Julia driver, figures. Its README is the study write-up. `shared_probability_v2` is the paper's Compass `C=5` figure; the v3 pilot failed its acceptance test. |
| `experiments_planned/` | drivers | Follow-up experiments. The fine-Compass `C` sweep and the `C=0.4` attribution ran; the rest did not. Outputs go to the git-ignored `experiments_planned/outputs/`. |
| `src/`, `scripts/` | legacy | Original relaxed-space hybrid-suspension pipeline (section below). `scripts/train.py` exits on purpose. |
| `pipelines/`, `time series/` | non-runnable | Stage inventories over `src/`, `scripts/` and `time series/`. |
| `compass_goswami_output/` | tracked output | Goswami period-doubling reproduction from `scripts/goswami_period_doubling/compass_goswami.py`. |
| `next_steps.md` | plan | Planned experiments; none has run. |

## Environments

Clone with `--recurse-submodules`, or run `git submodule update --init`; the Julia environment needs the submodule. The clone downloads about 530 MB; checked out, `period_doubling/data*/` alone takes about 800 MB.

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt   # unpinned: newest versions
julia --project=period_doubling/julia -e 'using Pkg; Pkg.instantiate()'             # Manifest resolved with Julia 1.12.6
```

- There is one Julia environment, `period_doubling/julia`. Its Manifest dev-paths `../../CyclingSignatures.jl` and fetches the unregistered `StepFunctions.jl` from `github.com/davidhien/StepFunctions.jl`. Every driver calls `Pkg.activate` on it, so `--project` is optional.
- `time series/cycling_signature/` is Kaito's handoff environment; its Manifest points to a Windows path. Do not use or modify it.
- Devices: `src/` defaults to MPS, then CUDA, then CPU. `chyll_v2` defaults to `cuda` and falls back to CPU; pass `--device mps` on Apple Silicon.
- Training is seeded (NumPy, torch, DataLoader workers; trainers accept `--seed`) since commit `1d33dba`, but deterministic algorithms are not enforced, so results differ across devices. The canonical checkpoints were trained before that commit.
- Each Julia run is single-threaded. `experiments_planned/manage_fine_compass_jobs.py` runs regimes in parallel.

## Checks

There is no test suite and no linter. The available checks:

- `julia period_doubling/julia/smoke_test.jl`: circle lift, expects `beta1 = 1`.
- `python chyll_v2/scripts/train_rimless.py --smoke` (same flag on every `chyll_v2` trainer): tiny curriculum, writes the git-ignored `chyll_v2/runs/*_smoke/`.
- `period_doubling/generate_all.py` exits 1 when a periodic regime misses its expected period; `--quick` shortens the run.
- `python period_doubling/plot_steady_compass_orbits.py --check-only`.

## Regenerating results

The working directory matters:

- From `code/`: the `chyll_v2` trainers (run directories are relative to `code/`), the `cycling_signature` scripts, `experiments_planned/`.
- From `code/period_doubling/`: `generate_all.py`, `export_latent_lifts.py`, `plot_atlas.py`, `plot_signatures.py`.
- Julia drivers ignore the working directory. `period_doubling/julia/run_signatures.jl` resolves relative paths against its own folder, and `chyll_v2/cycling_signature/julia/run_subsegments.jl` resolves them against `code/`. Pass absolute paths to both. The `julia` commands in `period_doubling/README.md` (lines 91-127, prefixed `code/` and run from the parent folder) do not resolve as written.

Training (from `code/`): rimless wheel and bouncing ball take Phase A, then Phase B with `--load-from`, as in `chyll_v2/README.md`. The Phase-A checkpoints are git-ignored, so Phase B needs a fresh Phase A. The compass models are `python chyll_v2/scripts/train_compass.py --slope-config {phi_1,phi_2,phi_3,phi_4_cloud}`. The stored `compass_gait_phi007` came from a default `train_compass.py` run (its `config.json` has `run_dir=chyll_v2/runs/compass_gait`) that was renamed afterward; reproduce it with `--run-dir chyll_v2/runs/compass_gait_phi007 --figure-dir chyll_v2/figures/compass_gait_phi007`.

Example 2: `python chyll_v2/cycling_signature/export/prepare_compass_lift.py` (defaults to `phi007`), then `run_subsegments.jl` on `chyll_v2/cycling_signature/data/compass_gait_phi007` with the parameters in that folder's `*_metadata.txt` (boxsize 0.3, sb-radius 1, lengths `20:10:600`, 200 runs), then `chyll_v2/cycling_signature/plot/plot_signature_figures.py` with `--data-dir` and the prefix flags set (its defaults are the rimless Phase-B files).

Example 3 and Roessler (from `code/period_doubling/`):

1. `python generate_all.py --system {compass,roessler}` writes `data/<system>/`. The README does not record the command for the fine compass set; `--system compass --dt 0.005 --out-root data_fine` matches its stored reports (dt 0.005, t_span 400).
2. `python export_latent_lifts.py` (needs the per-slope compass models) writes `data/compass_gait_latent/`; add `--untrained` for the control. The fine set needs `--data-dir`, `--out-dir` and `--n-s 26`.
3. `run_signatures.jl`. The production parameters are in `README.md`: raw compass at lines 213-225, latent dt 0.02 at 261-264, fine latent at 332-334. Roessler was run with `run_signatures.jl` at boxsize 1.5, sb-radius 1, stride 2, lengths `50:50:1500`, 150 runs, eval radii 0.5/1.0/1.5 (see `data/roessler/signatures/*_metadata.txt`); the Roessler command in the README uses other parameters and does not match the stored outputs.
4. `python plot_signatures.py --system {roessler,compass,compass_latent} --data-root <abs> --fig-dir <abs>`. The defaults of both flags are paths on the Mac (`plot_signatures.py:742-747`).

`python chyll_v2/scripts/analyze_compass_cascade.py` gives DBSCAN counts of encoded return-map states. It is a recurrence diagnostic, not topological evidence.

Provenance `*_metadata.txt` and `report_*.txt` files under `period_doubling/data*/` record the Mac paths they were produced with; regenerated files will record the new ones.

## Legacy relaxed-space pipeline (`src/`, `scripts/`)

```bash
python scripts/train_rimless.py            # two-phase rimless training
python scripts/train_compass.py            # compass gait (experimental)
python scripts/replot.py                   # figures from saved models
python scripts/true_suspension.py [--height 0.5 --azim -60 --elev 30]
python scripts/explore.py [--azim 30 --elev 45]
python scripts/generate_series.py          # rimless, 1M steps, tau=0.001
python scripts/generate_series_compass.py  # compass, 400 steps, tau=0.05
```

Outputs go to `runs/{system}/model.pt`, `figures/{system}/` and `data/{system}/`, all git-ignored except the stored files.

Three networks learn `(suspension state) -> (latent manifold) -> (suspension state)`, all GELU MLPs with `embed_dim = state_dim + 1 + embed_extra`:

- **E** (`R^{n+1} -> R^d`): residual MLP initialized near the identity-padded input; not pinned at `s=0`.
- **F** (`R_+ x R^d -> R^d`): time-conditioned residual MLP for the discrete semiflow.
- **D** (`R^d -> R^{n+1}`): residual decoder for the physical state and the cylinder coordinate.

Archived checkpoints load through legacy network classes chosen from their state-dict shapes.

| Loss (`losses.py`) | Weight | Purpose |
|------|--------|---------|
| Dynamics | 1.0 | `F(dt, E(x_i)) = E(x_{i+1})` |
| Gluing | 3.0 | `E(guard, 1) = E(reset, 0)`, sampled symbolically on the guard |
| Seam | 1.0 | Align arc and bridge tangents at both seams |
| Conformal | 0.01 | Control local metric distortion of `E` |
| Anti-collapse | 1.0 | Maintain latent-coordinate variance |
| Reconstruction | 1.0 | `D(E(x)) = x` away from quotient-boundary ambiguity |

The legacy one-sided UTB anchor remains, with weight zero. Phase I trains `E` and `F` without reconstruction; Phase II freezes them and trains `D` on masked reconstruction. Training uses AdamW, cosine scheduling, and gradient clipping at `max_norm=2.0`.

`BaseHybridSystem` (`system.py`) implements the mapping-cylinder semiflow (`generate_tau_timeseries`). The state carries `s in [0,1]`, the position on the cylinder: when `s > 0` the step advances along the cylinder to `s=1`, applies the reset and continues in the base space; when `s ~ 0` it integrates the ODE and enters the cylinder if the guard is hit before `tau` expires. Subclasses define `base_vector_field`, `is_guard_hit`, `reset_map`, `is_moving_forward` and `guard_direction` (+1 rimless, -1 compass). The compass gait uses `get_matrices(q, dq)` for the 2x2 `(M, N, G)` and an angular-momentum impact map with leg swap. `generate_suspension_dataset()` samples half the initial conditions at `s=0` and half on the cylinder.

Conventions: `config = HybridSuspensionConfig()` in `config.py` is a singleton that scripts mutate (CLI overrides are written back to it); scripts prepend `src/` to `sys.path`, so `src/` modules import each other by bare name (`from config import config`); plots use the Okabe-Ito palette and the shared `PUB_STYLE`.

| Math | Code |
|------|------|
| `H = (X, phi, G, r)` | `BaseHybridSystem` subclasses |
| mapping cylinder `X ∪ (G x [0,1])` | `s` coordinate of the state |
| quotient `(g,1) ~ r(g)` | gluing loss |
| embedding of `Sigma_H(X)` | E |
| `Phi_H(tau, .)` | F |
| learned inverse of the embedding | D |

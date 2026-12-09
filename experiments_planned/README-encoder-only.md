# Encoder-only ablation of the chyll_v2 model (E5b)

E5 is the matched multi-seed run of the full chyll_v2 model: `run_multiseed_matched.py`, seeds 1 to 5, outputs in `outputs/multiseed_matched_2026-11-17/`. E5b repeats it with the latent vector field removed, so that the two can be compared later. This file describes the setup only. It holds no results and no comparison.

## Files

| File | Role |
|---|---|
| `chyll_v2/chyll_v2/encoder_only.py` | loss terms, training loop, provenance digests |
| `chyll_v2/scripts/train_encoder_only.py` | trainer for the rimless wheel and the compass gait |
| `experiments_planned/run_multiseed_encoder_only.py` | queue driver, modeled on `run_multiseed_matched.py` |
| `experiments_planned/prepare_fd_tangent_lift.py` | copies a cascade lift with its finite-difference tangents into a sibling folder |
| `experiments_planned/check_encoder_only_matches_e5.py` | checks of the losses and of the equality of data, batches and initial weights with the full-model trainers |

No existing file is modified. The trainers, exporters and Julia driver of E5 are used as they are.

## What is trained

The full model encodes a slice `x_0, ..., x_{T-1}` of the tau-semiflow on the mapping cylinder, integrates the latent vector field from `E(x_0)`, and minimizes `w_x L_x + w_z L_z + w_g L_g + w_v L_v + w_c L_c`. There `L_x` decodes the rolled-out latent states and `L_z` compares the rolled-out latent states with the encoded ones. E5b removes the vector field, its ODE integration, and both uses of the rollout. The encoder `E` and the decoder `D` are trained on the same slices with

`L = w_x L_x + w_g L_g + w_v L_v + w_c L_c + w_conf L_conf`, where `z_k = E(x_k)`.

- `L_x`: mean squared error of `D(z_k)` against `x_k` over every sample and coordinate of the batch (`losses.reconstruction_loss`). The E5 term has no mask near the seam, so none is applied.
- `L_g`: mean of `|z_{k+1} - z_k|^2` over the detected gluing edges, that is the edges with `s_k >= 0.9` and `s_{k+1} <= 0.1` (`losses.gluing_loss`, unchanged). The pair is read off the trajectory; neither the guard nor the reset map is used.
- `L_v`: seam tangent matching over the detected seam edges `k` with `1 <= k <= T - 3`. A seam edge is a gluing edge or a cylinder-entry edge (`s_k <= 1e-8 < s_{k+1}`). With the backward difference `a_k = z_k - z_{k-1}` and the forward difference `b_k = z_{k+2} - z_{k+1}`, the seam edge itself being skipped, the two modes are: `velocity`, the mean of `|a_k - b_k|^2 / tau^2` (`losses.seam_velocity_loss`, unchanged, the term E5 uses in the rimless Phase B); `direction`, the mean of `1 - <a_k, b_k> / ((|a_k| + 1e-8)(|b_k| + 1e-8))` (`encoder_only.seam_direction_loss`), the cosine mismatch of `compute_seam_loss` in `src/losses.py` on the stencil of `seam_velocity_loss`. At equal step lengths `|a_k| = |b_k| = l` the velocity summand is `2 l^2 / tau^2` times the direction summand; the direction mode does not constrain the speed.
- `L_c`: sum over the latent coordinates of `max(0, 0.3 - Var_j)`, the variance being taken over all encoded samples of the batch (`losses.anti_collapse_loss`, unchanged).
- `L_conf`: mean over 64 random samples of the batch of `|| lambda I - J^T J ||_F^2` with `lambda = tr(J^T J) / (n + 1)`, where `J` is the Jacobian of `E` with respect to the augmented state `(x, s)`. This is `compute_conformal_loss` of `src/losses.py`, ported in `encoder_only.conformal_loss`. The original cannot be called on the chyll_v2 encoder, whose forward pass writes in place and fails under `vmap`; the port computes the same Jacobian by one reverse pass per latent coordinate.

The weights `w_x = 1`, `w_g = 3`, `w_c = 1` and the variance floor 0.3 are the configuration defaults, as in E5.

## Arms

The loss list of the request (gluing, seam tangent matching on finite-difference directions, reconstruction, anti-collapse, conformal) and the E5 weights differ in the seam and conformal terms, so two arms are run.

| Run | Arm `spec` | Arm `e5_weights` | E5, for reference |
|---|---|---|---|
| Rimless Phase A (horizons 5, 10, 25, 50, 100; 1000 steps each) | `w_v = 0`, `w_conf = 0.01` | `w_v = 0`, `w_conf = 0` | `w_v = 0`, `w_z = 1` |
| Rimless Phase B (from Phase A; horizons 50, 100; 500 steps each) | `w_v = 1` direction, `w_conf = 0.01` | `w_v = 1` velocity, `w_conf = 0` | `w_v = 1` velocity, `w_z = 1` |
| Compass `phi = 0.07` (default horizons and steps) | `w_v = 1` direction, `w_conf = 0.01` | `w_v = 0`, `w_conf = 0` | `w_v = 0`, `w_z = 1` |
| Compass cascade `phi_3` (default horizons and steps) | `w_v = 1` direction, `w_conf = 0.01` | `w_v = 0`, `w_conf = 0` | `w_v = 0`, `w_z = 1` |

Arm `e5_weights` is the E5 loss with `L_z` deleted and the rollout in `L_x` replaced by the encoded samples; `check_encoder_only_matches_e5.py --mode losses` verifies this identity against `losses.compute_losses`. Arm `spec` keeps the two-phase schedule of the rimless wheel, with the seam term entering in Phase B as in E5, and uses `w_v = 1`, the rimless Phase B value, for the compass runs. The conformal weight 0.01 is the value of the `src/` pipeline.

## Identical to E5 for a given system and seed

- Configuration defaults (`make_default`) and the command-line overrides of the E5 commands.
- Seeding (`train.seed_training`).
- Training data: the same call of `generate_trajectories`, hence the same simulator calls and random draws.
- Jump detection and relaxation: the cylinder samples of the tau-semiflow and the masks of `identify_gluing_bool` and `identify_seam_bool` with the same thresholds.
- Curriculum windows and mini-batches: `make_slice_loader` with the same horizon, batch size and loader seed, so batch number `k` of a horizon holds the same slices.
- Encoder and decoder classes, latent dimension, and initial weights. The full `CHyLLv2Networks` bundle is built in the same order after the same seeding.
- AdamW learning rate and weight decay, cosine schedule with the same `T_max`, number of steps, gradient-clipping threshold.
- The exporters, the Julia driver and their parameters, and the subsegment seed 20260512 (matched starts).

`check_encoder_only_matches_e5.py --mode data` runs both trainer scripts for one step per horizon and compares the configurations, the trajectory arrays, the gluing indices, the seam masks, the loader arguments, the first mini-batch of each horizon and the initial weights.

## Not identical to E5

- The vector field is frozen and never evaluated. `model.pt` is the state dict of the full bundle, so the exporters load it unchanged, and it stores the vector field with its initial values. Do not export these checkpoints with `--tangent-source vfield`.
- `L_z` is removed and `L_x` decodes encoded samples instead of rolled-out latent states.
- The optimizer holds the encoder and decoder parameters only. The gradient norm that is clipped at 2.0 is taken over those parameters; in E5 it includes the vector-field gradients.
- Arm `spec` replaces `seam_velocity_loss` by the direction mode and adds the conformal term. The conformal subsample is drawn from a separate CPU generator seeded with the run seed.
- Removing the vector field shifts no random stream: the E5 training loop draws random numbers only through the seeded loader generator. GPU arithmetic is not deterministic in either run.
- A Phase B run starts from the encoder-only Phase A checkpoint.
- `config.json` has `w_z = 0.0` and one extra key, `"ablation": "encoder_only"`, which the configuration loaders of the exporters ignore. `train_log.jsonl` has an `L_conf` column and no `L_z` column. The figures are the loss history and `D(E(x))` against one trajectory; there is no rollout figure.

Each run folder holds `ablation.json` with the loss, the weights, these two lists, SHA-256 digests of the training data and masks, and the digests of the vector field before and after training.

## Signature pipeline

The export and signature commands are those of E5 with the output path replaced; the driver takes them from `run_multiseed_ensemble.build_plan`. The rimless wheel and `phi = 0.07` exports use `--tangent-mode tagaware` with the default `--tangent-source diff`, so their tangents are finite differences of the encoded samples within each arc and bridge, in E5 and here. For the cascade, `period_doubling/export_latent_lifts.py` writes `compass_period8_tangents.csv`, the encoder pushforward (JVP) of the physical tangents, and `compass_period8_tangents_fdta.csv`, the tag-aware finite differences; the E5 signature command reads the first. Neither file uses the latent vector field. E5b runs both:

- `signature_fd`: positions and finite-difference tangents copied to `lift_fd/compass_period8_fdta_{positions,tangents}.csv`, then the E5 signature command on that folder and base. This is the finite-difference result.
- `signature`: the literal E5 command on `lift/compass_period8`, with the JVP tangents.

The E5 lifts also contain `compass_period8_tangents_fdta.csv`, so a finite-difference signature of E5 can be produced later with `prepare_fd_tangent_lift.py` and the same Julia command. The E5 plan does not include it.

Matched starts: the Julia driver draws the subsegment starts from the seed and the number of samples of the lift. The rimless lift (960 samples) and the `phi = 0.07` lift (1260 samples) have a size that does not depend on the model, so their starts coincide across seeds, arms and E5. The cascade lift has 20001 arc samples plus 532 bridges of `n_s` samples, and the exporter chooses `n_s` per model from the latent step sizes; cascade starts coincide only between lifts with the same `n_s`. This is a property of the E5 command, which E5b keeps unchanged.

## Commands

Run from `code/` with the repository environment. Plan only (prints 120 commands, launches nothing, writes nothing):

```bash
.venv/bin/python experiments_planned/run_multiseed_encoder_only.py --seeds 1,2,3,4,5 --device cuda --cascade-slope phi_3 --output-root experiments_planned/outputs/multiseed_encoder_only_2026-11-17 --log-dir ~/runs/hcs/e5b
```

Execute: add `--execute`. The run is resumable; a stage with a marker in `_stages/` is skipped.

Queue on the GPU after E5, in tmux with a log. This exact command was launched on 2026-11-18 at 01:51 EST:

```bash
tmux new -d -s e5b-encoder-only 'set -o pipefail; cd /home/bernardo/Work/Projects/hybrid-cycling-signatures/code && { echo "[queue] $(date) waiting until the tmux session e5-multiseed (exact name) no longer exists; polling every 60 s"; until ! tmux has-session -t =e5-multiseed 2>/dev/null; do sleep 60; done; echo "[queue] $(date) e5-multiseed has ended; starting E5b"; .venv/bin/python experiments_planned/run_multiseed_encoder_only.py --seeds 1,2,3,4,5 --device cuda --cascade-slope phi_3 --arms spec,e5_weights --workers 5 --output-root experiments_planned/outputs/multiseed_encoder_only_2026-11-17 --log-dir /home/bernardo/runs/hcs/e5b --execute; } 2>&1 | tee /home/bernardo/runs/hcs/e5b-encoder-only.log'
```

On 2026-11-18 at 01:53 the queue was relaunched with one more condition, to keep at least 3 GB of memory free on the shared machine: after `e5-multiseed` ends it waits until `MemAvailable` is at least 11 GB, then starts the same driver command. Its log appends to the same file with `tee -a`. The command now running is:

```bash
tmux new -d -s e5b-encoder-only 'set -o pipefail; cd /home/bernardo/Work/Projects/hybrid-cycling-signatures/code && { echo "[queue] $(date) relaunched with a memory guard; waiting until the tmux session e5-multiseed (exact name) no longer exists; polling every 60 s"; until ! tmux has-session -t =e5-multiseed 2>/dev/null; do sleep 60; done; echo "[queue] $(date) e5-multiseed has ended; waiting for at least 11 GB MemAvailable (5 workers need about 8 GB, and 3 GB must stay free)"; until [ $(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo) -ge 11 ]; do sleep 120; done; echo "[queue] $(date) starting E5b"; .venv/bin/python experiments_planned/run_multiseed_encoder_only.py --seeds 1,2,3,4,5 --device cuda --cascade-slope phi_3 --arms spec,e5_weights --workers 5 --output-root experiments_planned/outputs/multiseed_encoder_only_2026-11-17 --log-dir /home/bernardo/runs/hcs/e5b --execute; } 2>&1 | tee -a /home/bernardo/runs/hcs/e5b-encoder-only.log'
```

The log `~/runs/hcs/e5b-encoder-only.log` starts with a `[queue] ... waiting` line and gets a `[queue] ... starting E5b` line when the wait ends; nothing runs on the GPU before that line. The `=` in `-t =e5-multiseed` asks tmux for an exact session name. Without it tmux falls back to a prefix match once `e5-multiseed` is gone, and the loop would keep waiting while a session such as `e5-multiseed-cpu` exists. With it, E5b starts when the GPU run ends even if the CPU twin `e5-multiseed-cpu` is still running. To cancel the queue before it starts, kill the session `e5b-encoder-only`; nothing has been written by then.

Checks, on the CPU:

```bash
.venv/bin/python experiments_planned/check_encoder_only_matches_e5.py --mode losses
.venv/bin/python experiments_planned/check_encoder_only_matches_e5.py --mode data --system compass_gait --slope-config phi_3 --seed 1 --scratch <folder outside code/>
```

`--arms spec` or `--arms e5_weights` restricts the driver to one arm. `--test-train-args` and `--test-signature-args` append options to the training and Julia commands for short test runs; the driver refuses them for an output root inside `experiments_planned/outputs/`. The trainer options `--n-trajectories` and `--log-every` exist for the same purpose; a non-default `--n-trajectories` changes the training data.

## Output layout

```
experiments_planned/outputs/multiseed_encoder_only_2026-11-17/
  encoder-only-plan.json            arms, seeds and every command
  encoder-only-outcomes.json        status and time of every stage
  _stages/<arm>_<experiment>_seed_XXX_<stage>.done
  <arm>/ensemble_summary.csv        same columns as the E5 summary; the finite-difference cascade runs are listed as phi_3_fd
  <arm>/rimless/seed_XXX/phase_a/   model.pt, config.json, ablation.json, train_log.jsonl, figures/
  <arm>/rimless/seed_XXX/phase_b/   same files; the exported model
  <arm>/rimless/seed_XXX/lift/      rimless_seed_XXX_{positions,tangents}.csv, subsegments_rimless_seed_XXX_*
  <arm>/phi007/seed_XXX/run/        model.pt, config.json, ablation.json, train_log.jsonl, figures/
  <arm>/phi007/seed_XXX/lift/       compass_phi007_seed_XXX_{positions,tangents}.csv, subsegments_compass_phi007_seed_XXX_*
  <arm>/phi_3/seed_XXX/runs/compass_gait_phi_3_5.02deg/   model.pt, config.json, ablation.json, train_log.jsonl, figures/
  <arm>/phi_3/seed_XXX/lift/        compass_period8_{positions,tangents,tangents_fdta}.csv, subsegments_compass_period8_* (JVP tangents, literal E5 command)
  <arm>/phi_3/seed_XXX/lift_fd/     compass_period8_fdta_{positions,tangents}.csv, compass_period8_fdta_provenance.json, subsegments_compass_period8_fdta_* (finite-difference tangents)
```

`<arm>` is `spec` or `e5_weights`. The folders below `<arm>/` have the layout of `outputs/multiseed_matched_2026-11-17/`, with `lift_fd/` added. Per-stage logs are `~/runs/hcs/e5b/<arm>_<experiment>_seed_XXX_<stage>.log`. The driver starts one worker per arm and seed, five at a time, arm `spec` first.

On 2026-11-19 at 04:35 the waiting GPU queue was replaced, before anything had started, by a run on the CPU alongside the E5 GPU lane. The Example 3 queue had ended at 04:32 and the CPU was idle, and one single-threaded CPU process trains this model faster than a share of the GPU. The output root and the log files are unchanged, and the configurations record `device = cpu`. The device-matched comparison is with the E5 CPU lane (`outputs/multiseed_matched_cpu_2026-11-17/`). The command now running:

```bash
tmux new -d -s e5b-encoder-only 'set -o pipefail; cd /home/bernardo/Work/Projects/hybrid-cycling-signatures/code && { until [ $(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo) -ge 10 ]; do sleep 120; done; .venv/bin/python experiments_planned/run_multiseed_encoder_only.py --seeds 1,2,3,4,5 --device cpu --cascade-slope phi_3 --arms spec,e5_weights --workers 5 --output-root experiments_planned/outputs/multiseed_encoder_only_2026-11-17 --log-dir /home/bernardo/runs/hcs/e5b --execute; } 2>&1 | tee -a /home/bernardo/runs/hcs/e5b-encoder-only.log'
```

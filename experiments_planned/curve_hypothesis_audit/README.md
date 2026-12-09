# Curve hypothesis audit

Tools to check, for a stored cycling-signature run, how much of the result depends on the curve hypothesis of `CyclingSignatures.jl`, and to recompute the ranks without it in the same comparison space Y. The package is used read-only; nothing here modifies it, and no tool writes into the folder of a run.

## Why

`trajectory_barcode(Val(:DistanceMatrix), ...)` returns, for a pair (i, j) with d_C(p_i, p_j) <= r, the cycle `curve_cycle(i, j)`: the edges (i, i+1), ..., (j-1, j) and the closing edge (i, j). The consecutive edges are used at every radius whatever their length, so the "radius" of a stored table bounds the closing edge only. A consecutive pair across a reset, a seam or a fast part of the flow is always joined, and `map_edge_to_cubes` sends it into Y by the boxes of the straight segment, dropping the boxes that are not in Y and joining the remaining gaps with `fix_edge` (a breadth-first shortest path among nearby boxes of Y). A result at radius r is covered by an offset or Rips argument only when r is above the largest consecutive distance.

## Files

| File | Tool | Role |
|---|---|---|
| `edge_classes.py` | T2 | ground-truth tags, edge classes, reset detection rules, synthetic tests |
| `consecutive_report.jl` | T1 | consecutive distances, package violation counts per radius and per edge class, affected stored segments |
| `signature_modes.jl` | T3 | ranks in modes `curve`, `split`, `cloud`, each with the literal and the corrected edge map, in the run's own Y; validation, triangle test, repair statistics |
| `check_edge_chain_boundary.jl` | T3 | boundary of the edge chains under both edge maps |
| `run_audit.py` | T4 | runs T2, T1, T3 for one run descriptor |
| `cha_common.jl` | | shared Julia helpers |
| `independent_checks.py` | review | independent recomputation of T1 and of the edge classes; synthetic circle lifts with known ranks |
| `independent_checks.jl` | review | independent ranks (breadth-first forests, no union-find, no `cha_common.jl`) against T3 and the package |
| `descriptors/*.json` | | descriptors of the archived rimless and compass runs (finite-difference and vfield tangents) |

Interpreters: `PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python`, `JL="/home/bernardo/.juliaup/bin/julia --project=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia"`. Set `JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1`. All paths absolute.

## T4: one command per run

```bash
$PY run_audit.py --descriptor descriptors/archived_compass_phi007_diff.json --out-root <new output dir>
```

Writes `<out-root>/<label>/`: `tags.csv`, `edges_stride<s>.csv`, `T1/`, `T3/`, `T1.log`, `T3.log`, `audit_summary.json`, `audit_summary.txt`. It refuses an existing non-empty folder (pass `--force` to add to it) and any folder inside the run's folder. `--skip-t3` runs T2 and T1 only (seconds). The docstring of `run_audit.py` lists every descriptor key. The essential ones: `positions`, `tangents`, `boxsize`, `sb_radius`, `stride`, `r_max` (the run's values), `report_radii` (radii at which the run's results are reported), `stored_dir` and `stored_prefix` (the tool reads `<prefix>_rank_heatmap_rank0.csv` for the radius grid, `<prefix>_segment_starts.csv` and `<prefix>_birth_summary.csv`; override with `stored_heatmap`, `stored_starts`, `stored_births`), and `ground_truth`.

Ground truth (`ground_truth.type`):

- `chyll-tags`: lifts of `chyll_v2/cycling_signature/export/prepare_*_lift.py`. Reruns the exporter's deterministic simulation, rebuilds the arc and bridge tags as `encode_lift` does, re-encodes with the model and reports the largest deviation from the stored `.npy` (in `tags.json`; it was 9.5e-7 on both archived lifts). Stops if the sample count differs.
- `npz`: an `.npz` with a kind array and a piece array, for example the exact-suspension files (`kind` 0 arc, 1 bridge, 2 corner fill; `piece`).
- `tags_csv` (per sample, before the stride) or `edges_csv` (per consecutive pair, after the stride), in the formats below.
- `detect`: no ground truth; the fixed threshold rule of T2 makes the classes (jump or flow) when its validity condition holds, and the split mode is skipped otherwise.
- `none`: T1 without classes, T3 without the split mode.

With `stride > 1` the classes are those of the strided consecutive pairs; an edge whose endpoints lie on two different arcs is a jump edge even if the original samples between them include a bridge.

## T2: `edge_classes.py`

```bash
$PY edge_classes.py chyll-tags --system rimless|compass --model M --config C --stored-lift <base>.npy --n-impacts K --n-s 50 --max-time T [--phi 0.07 --ic-offset ...] --out tags.csv
$PY edge_classes.py npz-tags --npz F.npz [--kind-key kind --piece-key piece --kind-map 0:arc,1:cylinder,2:corner_fill] --out tags.csv
$PY edge_classes.py classify --tags tags.csv --stride s --out edges.csv
$PY edge_classes.py detect --positions P --tangents T --C c --stride s --V v --dt h --sigma e [--j-min J] [--edges edges.csv] [--reset-classes jump] --out-prefix PREFIX
$PY edge_classes.py synthetic-test --out-dir DIR
```

Formats. Tags: `sample_index,piece_kind,piece_id` (1-based, `piece_kind` in `arc`, `cylinder`, `corner_fill`). Edge classes: `edge_index,i,j,class,subclass` with j = i + 1 after the stride; class `flow` (same arc), `cylinder` (same bridge), `seam` (arc and bridge; subclass `seam_arc_to_cyl` or `seam_cyl_to_arc`, the second one carries the gluing gap), `jump` (two different arcs, no bridge sample between them: raw data), `corner_fill`, `other`.

Detection. The fixed threshold flags a pair as a reset when d > tau = V dt + 2 sigma, where V bounds the flow speed in the metric used, dt is the sampling step after the stride and sigma bounds the noise per sample (all declared). It is valid when J_min > 2 V dt + 4 sigma. The tool reports tau and the bound; without a declared `--j-min` it takes, when ground truth is given, the lower bound J_min >= min over reset edges of d - V dt - 2 sigma, and it also checks that no flow or cylinder edge exceeds tau and that every reset edge exceeds tau (a declared `--j-min` contradicted by the ground truth is refused). If the condition fails or cannot be checked it writes `condition not met` (or `unverifiable`) and no detection. Without ground truth the rule rests entirely on the declared J_min, V, dt and sigma: a wrong declaration is not detectable from the data, and the detection is then wrong without warning. On success it writes `PREFIX_detected_edges.csv` (an edge-class file usable by T1 and T3) and `PREFIX_detection.json`. The largest-gap rule (threshold in the middle of the largest gap of the sorted consecutive distances) is implemented only to document its failure: with resets of sizes 1 and 3 it puts the threshold between them and misses the resets of size 1 (`synthetic-test`).

## T1: `consecutive_report.jl`

```bash
$JL consecutive_report.jl --positions P --tangents T --boxsize 0.3 --sb-radius 1 [--C c] [--stride s] \
  --report-radii 0.001 --grid-heatmap <prefix>_rank_heatmap_rank0.csv [--edges edges.csv] \
  [--starts <prefix>_segment_starts.csv] --out-dir DIR
```

Builds `RefinedEquidistantTrajectory([X; TX])` after the stride and `DynamicDistance(d, C)` with C = boxsize * sb_radius, as the drivers do, and calls the package's `max_consecutive_distance` and `curve_hypothesis_violations` (count of consecutive pairs with d >= r). Outputs: `consecutive_distances.csv` (every pair: class, d_C, position part |p - q|, direction part C |u - w|), `violations_by_radius.csv` (every reported and grid radius: package count, count per class, `below_bound` = r <= largest consecutive distance), `segments_affected.csv` (per radius and stored length: fraction of the stored segments with at least one violating pair), `consecutive_summary.json` (maxima per class and subclass with their position and direction parts, flags at the reported radii, smallest grid radius above the bound). Cost: seconds plus about 30 s of Julia start-up.

## T3: `signature_modes.jl`

```bash
$JL signature_modes.jl --positions P --tangents T --boxsize 0.3 --sb-radius 1 --r-max R [--stride s] \
  --grid-heatmap <prefix>_rank_heatmap_rank0.csv --report-radii r1,r2 --starts <prefix>_segment_starts.csv \
  [--edges edges.csv] [--stored-births <prefix>_birth_summary.csv] [--modes curve,split,cloud] \
  [--edge-max e] [--ext-r-max E --ext-subdivisions n] [--field 2] [--max-rank k] \
  [--edge-maps literal,corrected] [--package-check n] [--tri-samples n] [--tri-radii ...] [--lengths 100,200] [--max-runs n] --out-dir DIR
```

Principle. The trajectory space is built by `utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; flt_max_heuristic=r_max)` after the stride, so Y, its cohomology basis and the metric are those of the run. Each edge (p_i, p_j), i < j, gets the vector a(i, j) = `annotate_chain(carrier, map_edge_to_cubes(cs, p_i, p_j))` mod p. For one segment and one filtration of its edges, union-find with vector-valued potentials adds the edges in order of filtration value; an edge inside a component closes a fundamental cycle whose value is P(i) + a(i, j) - P(j), and the rank at r is the rank of the span of these values for the edges with filtration value <= r. Scale convention: an edge enters at its length d_C, as the package's births do, and the rank at r counts the births <= r.

Modes. `curve`: every consecutive edge enters at 0 whatever its length, every other pair at its length (the package's cycles; for validation). `split`: a consecutive edge enters at 0 only if it is a flow or cylinder edge; jump, seam, corner-fill and other consecutive edges enter at their length, like every other pair (needs `--edges`). `cloud`: every edge enters at its length (graph of the Vietoris-Rips filtration, no curve hypothesis).

Only pairs with d_C <= `--edge-max` are mapped (default: the largest radius asked for, which must not exceed it), so the ranks are exact up to that radius. `--ext-r-max` adds heatmaps on a grid [0, E] beyond the stored one.

Outputs (`<v>` = `<mode>_<map>`): `births_<v>.csv` (per stored segment: births and number of components at the reported radii), `rank_heatmap_<v>_grid_rank<k>.csv` (same layout as the stored `*_rank_heatmap_rank<k>.csv`, directly comparable), `rank_heatmap_<v>_ext_rank<k>.csv`, `rank_at_radius_<v>.csv`, `consecutive_edge_vectors.csv` (both annotations and both boundary checks per consecutive pair), `repair_stats.csv` (one row per group and map), `triangles.csv` (one row per kind, map and radius), `modes_summary.json` (validation, timings).

Checks inside T3:

- Validation (`--stored-births`): births of `curve_literal` (cut at r_max) against the stored births of every segment, and the rank counts recomputed from the stored births (`heatmap_cells_with_different_rank_counts`); with `--grid-heatmap <prefix>_rank_heatmap_rank0.csv` and no `--lengths` or `--max-runs`, also the stored heatmap files themselves, cell by cell (`curve_vs_stored_heatmap_files`); `--package-check n` reruns the package's `cycling_signature` on n random stored segments and compares it with both. With `--field` other than 2 the comparison with the stored births (computed over F_2) measures the field dependence, not the tool.
- Triangles: the graph cycle space has the same image as H_1 of the Rips complex only if triangle boundaries map to zero in H_1(Y). `triangles.csv` gives, per radius, the fraction of random triangles of diameter <= r with a nonzero boundary, and the same for the triangles (i, j, j+1) and (i, i+1, j) that the package's component construction uses.
- Repairs: `repair_stats.csv` gives, per consecutive edge class, per length bin of the other pairs and for all edges of length <= each reported radius, and per edge map: the fraction and number of edges in the branch of box distance >= 2 (`frac_sb_branch`, `n_sb_branch`: the edges that go through `edge_boxes_sphere_bundle`, the only ones where the maps differ), with boxes dropped (not in Y), with `fix_edge` gaps, whose chain is a path between the endpoint boxes, unmapped (error), with a nonzero annotation, and whose annotation differs between the maps.

Edge maps. Every mode is run with two edge maps (`--edge-maps literal,corrected`, the default), and every output of a mode carries the suffix of its map: `births_curve_literal.csv`, `rank_heatmap_split_corrected_grid_rank1.csv`, keys `cloud_corrected_r0.05` in the summaries. `literal` is the package's `map_edge_to_cubes`. `corrected` differs in one branch only, implemented in `cha_common.jl` (`edge_boxes_corrected`): the package's `edge_boxes(::SBCubicalComparisonSpace, x1, x2)` computes the endpoint boxes in box units (x / boxsize), but when they are at Chebyshev distance >= 2 it calls `edge_boxes_sphere_bundle(x1[1:d], x2[1:d], ...)` with the positions not divided by boxsize (comparison-space.jl line 434, then lines 496-516). For boxsize != 1 the position coordinates of the returned boxes are round(p) instead of round(p / boxsize); those boxes are mostly not in Y, `induced_one_chain` drops them, and what remains is not a path between the endpoint boxes. The corrected map divides the positions by boxsize before the same call and keeps everything else (dropping, `fix_edge`, annotation). The two maps coincide on edges whose endpoint boxes are equal or adjacent. Mode `curve` with the literal map (`curve_literal`) is the one validated against the stored outputs; `curve_corrected` shows what the package would give with the fix. Give every split or cloud result both ways.

`check_edge_chain_boundary.jl` (same lift inputs plus `--edge-max`) counts, by endpoint box distance, the edges whose chain has boundary [box(q)] - [box(p)] under each map, and the zero chains. On the archived lifts with the literal map, every edge in the branch of box distance >= 2 gets the zero chain (6994 of 6994 compass pairs with d_C <= 0.5, 225 of 225 rimless pairs with d_C <= 0.3), and `fix_edge` was never called on any measured edge.

Cost (measured on this machine at load above 20, single thread): building the trajectory space about 40 s (cohomology of Y); mapping 2787 rimless edges 5 s (mostly compilation), 128041 compass edges 8 s; segment passes for the 2900 rimless segments 0.1-1 s per mode with 2787 edges and about 5 s per mode with 48255 edges; for the 11800 compass segments with 128041 edges 49 s (curve), 206 s (split), 188 s (cloud); `--package-check 40` 11-14 s. A full T4 run took about 9 minutes for a compass run and 2-3 minutes for a rimless run; memory stayed far below 1 GB. The number of mapped pairs is printed first (`edges: ...`); it grows quickly with `--edge-max`, so try `--max-runs 10` first. With both edge maps every segment pass runs twice: the archived compass run (11800 segments, 128041 edges) took 36-42 s per map for curve, 151-178 s per map for split and about 172 s per map for cloud, about 15 minutes for the whole T4 run.

## Independent review (2026-11-18)

The tools were read against the specification and the package sources (`trajectory.jl`, `dynamic-distance.jl`, `distance-matrix-persistence.jl`, `cycling-signature.jl`, `comparison-space.jl`, `lin-alg-util.jl`, `subsegment-experiments.jl`, both drivers) and checked with `independent_checks.py` and `independent_checks.jl`, which share no code with the tools: NumPy recomputation of d_C, classes, violation counts and affected segments; ranks from a breadth-first spanning forest with potentials (an edge traversed against i < j contributes -a(i, j)) and Gaussian elimination over F_p. The only shared part is the package's `map_edge_to_cubes` and `annotate_chain`, and for the corrected map a separate implementation of the same branch. Outputs: `experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/tools_validation/review_independent/`.

Validation results (all counts read from the output files):

- Synthetic circle (`synthetic_circle/`): radius 1, traversed twice (second turn at radius 1.004), 628 samples per turn, boxsize 0.3, C = 0.3, beta1(Y) = 1. Without a gap, curve, split and the package give rank 1 from r = 0.004 and cloud from r = 0.010005 (the flow chord). With a gap of 0.2 rad in each turn, crossed by one consecutive edge per turn (d_C 0.19977 and 0.20057), curve and the package give rank 1 from r = 0.004, split and cloud give rank 0 up to r = 0.1997 and rank 1 from r = 0.1998 (birth 0.19977). T3, the package and the independent ranks agree at all 14 radii over F_2 and F_43.
- Two circles joined by a segment traversed both ways (`synthetic_two_circles/`, 4166 samples, beta1(Y) = 3, corners tagged as seams and jumps): on the 5 segments that contain both visits, curve and the package give rank 3 from r = 0.0041, split rank 2 from r = 0.0041, cloud rank 2 from r = 0.0101; up to r = 0.05 the third class exists only through the six free corner edges, the only consecutive edges where curve and split differ. 72 comparisons per mode, F_2 and F_43, no difference.
- Archived lifts, random stored segments, rank at each radius; every comparison agreed: rimless finite differences F_2 and F_43 (40 segments, 10 radii up to 0.3; 160 package and 400 T3 comparisons per mode each), rimless with the package rerun at r_max = 0.3 (30 segments, 210), rimless vfield F_2 (30 segments, 120 each), compass finite differences F_2 (40 segments, 9 radii up to 0.5, 360 each), F_43 (30 segments, 270 each), corrected map (30 segments, 180 each), compass vfield F_2 (30 segments, 270 each), compass with stride 2 (630 samples, 30 segments, 180 each). T3's own `--package-check`: 30 of 30 (rimless F_43), 30 of 30 (compass F_43), 30 of 30 (stride 2).
- Stored heatmap files: the curve heatmaps of the four archived T3 runs equal the stored `*_rank_heatmap_rank{0,1}.csv` in every cell (4669 cells per file for rimless, 5959 for compass); the new T3 check gives 0 of 4669 differing cells for rank 0 and rank 1 on the rimless vfield run.
- T1 and T2 against NumPy on the four archived lifts and on compass with stride 2: d_C equal within 1.2e-16, edge classes identical to T1's and to the edge files, package violation counts, per-class counts and `below_bound` flags identical at every radius (161 rimless, 101 compass), affected-segment counts identical in every row (4669, 5959, 303).
- Edge map antisymmetry: for every sampled edge (up to 1000 consecutive and 1000 other pairs per lift) the reversed edge has the negated chain and annotation.
- Box distance >= 2: the literal map gives the zero chain and the corrected map a chain with boundary [box(q)] - [box(p)] on every tested pair (225 rimless pairs with d_C <= 0.3, 3000 sampled compass pairs with d_C <= 0.5 on each tangent variant, 1752 with stride 2), and the annotation is the same under both maps on every one of them; T3 reports 0 edges with different annotations among all 48255 rimless finite-difference edges with d_C <= 0.3 and all 128041 compass finite-difference edges with d_C <= 0.5. The scale defect of the package therefore changes no rank of these two lifts up to r = 0.3 and r = 0.5; the rimless vfield lift has no pair of box distance >= 2 with d_C <= 0.002 (its stored grid), and the compass vfield lift was checked on the 3000 sampled pairs only. This has to be checked again on every other lift (`edges whose annotation differs between the literal and the corrected map` in `T3.log`).
- Field: rimless F_43 births equal the stored F_2 births on 2900 of 2900 segments. Compass finite differences, lengths 100, 200, 300, 460, 600 (1000 segments): in mode curve the first birth over F_43 is earlier than over F_2 on 403 segments and never later; the segments with rank >= 1 at r = 0.05 are 147 (F_2) against 175 (F_43) at length 300 and 198 against 200 at length 460, equal at the other lengths. Over F_2 these earlier cycles have an even annotation. Split and cloud have identical births over both fields on all 1000 segments.

Defects found in the tools:

1. FIXED. T3 reported "heatmap cells" compared with rank counts recomputed from the stored births, not with the stored heatmap files. T3 now also compares the files (`curve_vs_stored_heatmap_files`).
2. FIXED. T2 `detect` accepted a declared `--j-min` contradicted by the ground truth: with a reset edge at or below tau it reported status ok and missed the reset. It now reports `condition not met: declared bounds contradicted by ground truth` (test: `review_independent/synthetic_circle/detect_tests/`).
3. FIXED. T2 `detect` wrote the subclass `detected` on every edge, which T1 and T3 reported as a group containing all edges (`detected: n = 1217` in the T4 summary). The subclass is now empty.
4. FIXED. T4 with `ground_truth.type = detect` used `detection_detected_edges.csv` whenever the file existed, so with `--force` a file from an earlier run could be used after a failed detection. It now uses the status written by the same run (test: `review_independent/t4_stale_test/`), and the summary states it.

No defect was found in the metric (`DynamicDistance(d, boxsize * sb_radius)`), the stride (`X[:, 1:stride:end]` before the cover, as `run_signatures.jl`), the indices of the edge classes (edge k is (k, k+1) after the stride), the filtrations of the three modes (split and cloud never add a consecutive jump, seam, corner-fill or other edge before its length), the potentials and their orientation, the reduction mod p, the comparison space (the run's own points), the scale convention (an edge enters at its length, rank at r counts births <= r, as `dimension`) or the segment ranges (s:s+L-1, as `run_experiment`). The tool writer's report cites `trajectory.jl` lines 221-235; the functions are at lines 56-70. Its statement that above the bound all three modes agree with the stored values holds for compass only: for rimless the stored grid ends at 0.002, below the bound 0.2534, and the agreement at 0.255 is with mode curve.

Open: the package's literal edge map (comparison-space.jl:434) is left as it is; the choice of field for reported results (the stored runs and the descriptors use F_2, the package default); mode split treats both seam subclasses as non-free edges, as specified (on rimless the smallest split birth is 0.05992, just below the largest arc-to-cylinder seam step 0.05995).

Edge map, decision of 2026-11-18: results computed with our own code use the corrected edge map, and the literal map is kept only for validation against package outputs (mode `curve` with the literal map is the one compared with the stored package runs, and it reproduces them in most runs but not in all, since the package keeps one cycle per component of its distance complex and mode `curve` the whole cycle space, which can differ where chains are not paths, as in some compass E2 cells). The corrected map fixes only the unit defect at comparison-space.jl:434. It still drops the boxes outside Y and joins gaps with the package's `fix_edge`, which raises `Could not reach` on long raw jump edges, and the tools then leave those edges out with a warning in the log. Minimal examples of both package defects are in `defect_examples/`.

Commands for the family audits (from `code/experiments_planned/curve_hypothesis_audit`, in tmux with a log, one at a time):

```bash
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
JL="/home/bernardo/.juliaup/bin/julia --project=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia"
# one run: T2, T1, T3 (both edge maps), into <out-root>/<label>/
$PY run_audit.py --descriptor <descriptor.json> --out-root <new folder under experiments_planned/outputs/>
# quick look first: T2 and T1 only
$PY run_audit.py --descriptor <descriptor.json> --out-root <new folder> --skip-t3
# independent check of the T3 output of that run (30 or more stored segments, the reported radii and a few more)
$JL independent_checks.jl --positions <P> --tangents <T> --boxsize <b> --sb-radius <s> --stride <k> --r-max <run r_max> \
  --r-pkg <run r_max> --starts <stored starts> --edges <edge-class file used by the run> --radii <r1,...> --field <p> \
  --t3-dir <out>/<label>/T3 --t3-suffix _literal --n-segments 30 --out <out>/<label>/independent_check.json
```

The edge-class file used by the run is `<out>/<label>/edges_stride<k>.csv` (ground truth from tags), the `edges_csv` path, or `<out>/<label>/detection_detected_edges.csv`. `--radii` should contain the reported radii; `--lengths` and `--max-runs` restrict the sampled segments to those T3 evaluated. The package call allocates an L x L integer matrix (8 L^2 bytes, 72 MB at L = 3000), so keep L below about 10000.

A descriptor needs the run's `positions`, `tangents`, `boxsize`, `sb_radius`, `stride`, `r_max`, `report_radii`, `stored_dir` and `stored_prefix` (or `stored_heatmap`, `stored_starts`, `stored_births`), `field` and `ground_truth` (`chyll-tags`, `npz` for the exact-suspension files, `tags_csv`, `edges_csv`, or `detect` with declared `V`, `dt`, `sigma`, `j_min`); see the docstring of `run_audit.py` and `descriptors/`. For a raw-data arm with tags, mode split is the arm without chord-filled jumps; the chord-filled arm is mode curve, which reproduces the package. Check in every `T3.log` the line `validation curve vs stored`, the package check, and the number of edges whose annotation differs between the two maps.

## Rules

One Julia and one Python process at a time, single-threaded; long runs in tmux with a log. Outputs go under `experiments_planned/outputs/`, in new folders.

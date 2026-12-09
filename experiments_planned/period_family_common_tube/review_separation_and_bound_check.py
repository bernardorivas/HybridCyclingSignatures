"""Review checks of E4 written from scratch (no import of the experiment's code or of exact_suspension_lib)."""
import json
import sys
import numpy as np

OUT = "/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/period_family_common_tube_2026-11-17"
sys.path.insert(0, "/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling")
from compass import _vector_field  # noqa: E402


def load(d, base):
    P = np.loadtxt(f"{d}/{base}_positions.csv")
    U = np.loadtxt(f"{d}/{base}_tangents.csv")
    U = U / np.linalg.norm(U, axis=1)[:, None]
    return P, U


def dC(P1, U1, P2, U2, C):
    return np.maximum(np.linalg.norm(P1 - P2, axis=-1), C * np.linalg.norm(U1 - U2, axis=-1))


def chunked_min(Pa, Ua, Pb, Ub, C, mask_fn=None, chunk=400):
    """For each row of a, min over b of d_C, optionally masking pairs."""
    best = np.full(len(Pa), np.inf)
    arg = np.full(len(Pa), -1)
    for s in range(0, len(Pa), chunk):
        e = min(s + chunk, len(Pa))
        dp = np.sqrt(((Pa[s:e, None, :] - Pb[None, :, :]) ** 2).sum(-1))
        du = np.sqrt(((Ua[s:e, None, :] - Ub[None, :, :]) ** 2).sum(-1))
        d = np.maximum(dp, C * du) if C > 0 else dp
        if mask_fn is not None:
            d[mask_fn(np.arange(s, e))] = np.inf
        k = d.argmin(1)
        best[s:e] = d[np.arange(e - s), k]
        arg[s:e] = k
    return best, arg


res = {}
L = f"{OUT}/lifts_spacing0p005"
for slope, m in (("4p75", 2), ("5p00", 4)):
    PA, UA = load(L, f"compass_slope{slope}_period{m}_orbit_corner_filled")
    PG, UG = load(L, f"compass_slope{slope}_period1_orbit_corner_filled")
    r = {"N_A": len(PA), "N_G": len(PG)}
    for C in (1.0, 0.2):
        steps = dC(PA, UA, np.roll(PA, -1, 0), np.roll(UA, -1, 0), C)
        r[f"h_closed_C{C}"] = float(steps.max())
        r[f"closing_pair_C{C}"] = float(steps[-1])
        r[f"min_consecutive_C{C}"] = float(steps.min())
    # nonlocal minimum: exclude pairs whose along-curve d_C arclength (cyclic) is below a quarter of the mean stride length
    steps1 = dC(PA, UA, np.roll(PA, -1, 0), np.roll(UA, -1, 0), 1.0)
    s = np.concatenate([[0.0], np.cumsum(steps1[:-1])])
    total = steps1.sum()
    window = total / (4 * m)
    def mask(rows):
        diff = np.abs(s[rows][:, None] - s[None, :])
        diff = np.minimum(diff, total - diff)
        return diff < window
    nl, arg = chunked_min(PA, UA, PA, UA, 1.0, mask)
    i = int(nl.argmin()); j = int(arg[i])
    # number of strides between i and j: fraction of total arclength times m
    frac = ((s[j] - s[i]) % total) / total * m
    r["nonlocal_min_C1"] = float(nl.min())
    r["nonlocal_min_pair_stride_offset"] = float(frac)
    # minimum over pairs whose arclength offset is near an odd number of strides (within 0.25 stride)
    def mask_odd(rows):
        off = ((s[None, :] - s[rows][:, None]) % total) / total * m
        k = np.rint(off)
        good = (np.abs(off - k) <= 0.25) & (k.astype(int) % 2 == 1)
        return ~good
    odd, _ = chunked_min(PA, UA, PA, UA, 1.0, mask_odd)
    r["min_odd_offset_C1"] = float(odd.min())
    # directed distances
    dag, iag = chunked_min(PA, UA, PG, UG, 1.0)
    dga, _ = chunked_min(PG, UG, PA, UA, 1.0)
    r["sup_A_to_G_C1"] = float(dag.max())
    r["sup_G_to_A_C1"] = float(dga.max())
    dag0, iag0 = chunked_min(PA, UA, PG, UG, 0.0)
    r["sup_A_to_G_C0"] = float(dag0.max())
    # winding number by sample index of the nearest Gamma_1 sample
    theta = iag / len(PG)
    inc = np.roll(theta, -1) - theta
    inc = (inc + 0.5) % 1.0 - 0.5
    r["winding_index_based_C1"] = float(inc.sum())
    r["winding_max_step"] = float(np.abs(inc).max())
    res[f"period{m}"] = r
    print(m, r, flush=True)

# archive: arc-only consecutive bound of data_fine period 2 (stored states, unit vector field directions, pairs within one arc)
for name, folder in (("data", "data"), ("data_fine", "data_fine")):
    z = np.load(f"/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/{folder}/compass_gait/compass_period2.npz", allow_pickle=False)
    t, x, v = z["t"], z["x"], z["v"]
    meta = json.loads(str(z["meta_json"]))
    phi = float(meta["phi"])
    f = np.array([_vector_field(0.0, row, phi) for row in x])
    u = f / np.linalg.norm(f, axis=1)[:, None]
    imp = z["impact_times"]
    seg = np.searchsorted(imp, t, side="right")
    same = seg[1:] == seg[:-1]
    out = {}
    for C in (1.0, 0.2):
        d = np.maximum(np.linalg.norm(np.diff(x, axis=0), axis=1), C * np.linalg.norm(np.diff(u, axis=0), axis=1))
        out[f"arc_only_h_C{C}"] = float(d[same].max())
        d2 = np.maximum(np.linalg.norm(x[2:] - x[:-2], axis=1), C * np.linalg.norm(u[2:] - u[:-2], axis=1))
        same2 = seg[2:] == seg[:-2]
        out[f"arc_only_h_stride2_C{C}"] = float(d2[same2].max())
    out["v_vs_field_max_diff"] = float(np.abs(v - f).max())
    res[f"archive_{name}_period2"] = out
    print(name, out, flush=True)

with open(sys.argv[1], "x") as h:
    json.dump(res, h, indent=1)

# subsegment counts recomputed from the raw births
import csv
from collections import defaultdict
sub = {}
for prefix in ("slope4p75_period2", "slope5p00_period4"):
    counts = defaultdict(lambda: [0, 0])
    with open(f"{OUT}/subsegments_C1/{prefix}_subsegments.csv") as h:
        for row in csv.DictReader(h):
            births = [float(b) for b in row["births"].split(";") if b]
            for t in (0.04, 0.15):
                key = f"{row['field']} t={t} D={float(row['target_duration']):.1f}"
                counts[key][1] += 1
                counts[key][0] += int(any(b <= t for b in births))
    sub[prefix] = {k: f"{v[0]}/{v[1]}" for k, v in counts.items()}
    print(prefix, {k: v for k, v in sub[prefix].items() if "D=1.0" in k or "D=1.5" in k or "D=2.0" in k}, flush=True)
with open(sys.argv[1].replace(".json", "_subsegments.json"), "x") as h:
    json.dump(sub, h, indent=1)

"""Job lists for the F_43 step of E2c (2026-11-19).

Writes, under outputs/embedding_independence_2026-11-18/f43_2026-11-19/ (refuses to overwrite a job list):
  jobs_A.tsv: the births of every stored births file (same points, metric, phase, segments and tmax as the stored
              run), then the rimless tube barcodes, then the compass position tube barcodes.
  jobs_B.tsv: the compass direction and corner tube barcodes.
  tubes.json: the tube table used (system, level, embedding, 2R, points, metric).
Each tube gets a barcode at threshold 2R over F_2 (validation against the stored F_2 barcode) and over F_43.
The stored inputs are read only. Run with f43_rips_h1.jl batch <jobs file>.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs", "embedding_independence_2026-11-18"))
OUT = os.path.join(ROOT, "f43_2026-11-19")


def read_jobs(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def main():
    os.makedirs(os.path.join(OUT, "births"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "bars"), exist_ok=True)
    for name in ("jobs_A.tsv", "jobs_B.tsv", "tubes.json"):
        if os.path.exists(os.path.join(OUT, name)):
            sys.exit(f"refusing to overwrite {name}")

    # Births: the job line that produced each stored births file. Compass: explicit_H1 positions ran from jobs.tsv
    # (tmax 0.4 diam), the others from jobs_births_T0p2.tsv (tmax 0.2 diam), as recorded in ~/runs/hcs/e2c-julia*.log.
    births = []
    for f in read_jobs(os.path.join(ROOT, "rimless", "julia", "jobs.tsv")):
        if f[0] == "births":
            births.append(("rimless", f))
    cj = {f[-1]: f for f in read_jobs(os.path.join(ROOT, "compass_phi007", "julia", "jobs.tsv")) if f[0] == "births"}
    ct = {f[-1]: f for f in read_jobs(os.path.join(ROOT, "compass_phi007", "julia", "jobs_births_T0p2.tsv")) if f[0] == "births"}
    for out, f in cj.items():
        births.append(("compass_phi007", ct.get(out, f)))
    for f in read_jobs(os.path.join(ROOT, "validation_cyclingsignatures", "jobs.tsv")):
        if f[0] == "births":
            births.append(("validation_cyclingsignatures", f))
    births_lines = []
    births_map = {}
    for system, f in births:
        stored = f[-1]
        new = os.path.join(OUT, "births", system + "__" + os.path.basename(stored))
        births_lines.append("\t".join(f[:-1] + [new]))
        births_map[new] = {"system": system, "stored": stored, "tmax": float(f[-2]), "metric": f[2], "points": f[1]}

    # Tubes: 2R from results_reviewed.json; points and metric from the stored barcode jobs.
    tubes = []
    for system in ("rimless", "compass_phi007"):
        res = json.load(open(os.path.join(ROOT, system, "results_reviewed.json")))
        bj = read_jobs(os.path.join(ROOT, system, "julia", "jobs_barcode_T0p2.tsv"))
        for level, L in res["levels"].items():
            for emb, E in L["embeddings"].items():
                two_R = E.get("two_R")
                if two_R is None:
                    continue
                pts = os.path.join(ROOT, system, "julia", f"{emb}__{level}.csv")
                metric = None
                stored_bars = {}
                for f in bj:
                    if f[0] == "barcode" and f[1] == pts:
                        metric = f[2]
                        stored_bars[f[4]] = {"path": f[5], "T": float(f[3])}
                if metric is None:
                    sys.exit(f"no barcode job for {pts}")
                tubes.append({"system": system, "level": level, "embedding": emb, "two_R": two_R, "points": pts,
                              "metric": metric, "stored_bars": stored_bars,
                              "out_F2": os.path.join(OUT, "bars", f"{system}__{emb}__{level}__T2R__F2.csv"),
                              "out_F43": os.path.join(OUT, "bars", f"{system}__{emb}__{level}__T2R__F43.csv")})

    def bar_lines(t):
        return ["\t".join(["barcode", t["points"], t["metric"], repr(t["two_R"]), str(p), t[f"out_F{p}"]]) for p in (2, 43)]

    A = list(births_lines)
    B = []
    for t in tubes:
        if t["system"] == "rimless" or t["level"] == "positions":
            A += bar_lines(t)
        else:
            B += bar_lines(t)
    with open(os.path.join(OUT, "jobs_A.tsv"), "w") as f:
        f.write("\n".join(A) + "\n")
    with open(os.path.join(OUT, "jobs_B.tsv"), "w") as f:
        f.write("\n".join(B) + "\n")
    with open(os.path.join(OUT, "tubes.json"), "w") as f:
        json.dump({"tubes": tubes, "births": births_map}, f, indent=1)
    print(len(births_lines), "births jobs,", len(tubes), "tubes,", len(A), "lines in A,", len(B), "lines in B")


if __name__ == "__main__":
    main()

import sys, csv, json
from pathlib import Path
A, B = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for f in sorted(A.glob("births_*.csv")):
    g = B / f.name
    ra = list(csv.reader(open(f))); rb = list(csv.reader(open(g)))
    same = ra == rb
    nd = sum(1 for x, y in zip(ra, rb) if x != y) + abs(len(ra) - len(rb))
    res[f.name] = {"rows": len(ra) - 1, "identical_files": same, "differing_rows": nd}
for f in sorted(A.glob("rank_heatmap_*_grid_rank*.csv")) + sorted(A.glob("rank_at_radius_*.csv")):
    g = B / f.name
    res[f.name] = {"identical_files": open(f).read() == open(g).read()}
print(json.dumps(res, indent=1))
sa = json.load(open(A / "modes_summary.json")); sb = json.load(open(B / "modes_summary.json"))
print("edges window", sa["n_edges_other"], "global", sb["n_edges_other"], "annot differs", sa["n_edges_annotation_differs_between_maps"], sb["n_edges_annotation_differs_between_maps"])
print("rank summaries equal:", sa["rank_counts_at_report_radii_by_length(rank0..max_rank)"] == sb["rank_counts_at_report_radii_by_length(rank0..max_rank)"])

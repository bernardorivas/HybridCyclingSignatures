"""Print the main numbers of <run>/analysis/summary.json (inspection helper)."""
import json, sys
from common import OUT_ROOT
for run in sys.argv[1:]:
    s = json.load(open(OUT_ROOT / run / "analysis" / "summary.json"))
    print(run, "h", s["bound_h"])
    for rule, r in s["rules"].items():
        if "per_t" not in r:
            print(" ", rule, r); continue
        print(" ", rule, "R", r["R"], "largest admissible t", r["largest_admissible_t"], "grid", r["grid"][:1], "to", r["grid"][-1:])
        print("   admissibility threshold quantiles", r["admissibility_threshold_quantiles"])
        for t, p in r["per_t"].items():
            print("   t", t, p["category"], "adm", p["admissible"], "/", p["segments"], "F43", p["F43_rank_one"], "F2", p["F2_rank_one"],
                  "onset43", p["F43_onset_all"], "onset43adm", p["F43_onset_among_admissible"], "onset2", p["F2_onset_all"],
                  "box", p["box_cover_F2_rank_one"], p["box_cover_F2_onset"], "idx", p["index_histogram_admissible"], "full", p["full_trajectory"])

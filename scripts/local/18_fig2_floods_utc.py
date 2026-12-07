#!/usr/bin/env python3
"""Fig. 2 (floods) of the initial-state study, redrawn with the clock-corrected AGE observations (thesis, 19 Nov 2026).

Runs fig2() of 11_paper_figures.py unchanged, with two inputs replaced: the observed series are the six-hourly samples of
the corrected hourly means (HESS data/obs_utc.csv, UTC), and the NSE and peak-error panels read
results/figures/metrics_flood_gauges_v5_utc.csv from 17_flood_rescore_utc.py. Output: argv[1] (PDF path).
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(sys.argv[1])
HESS = ROOT.parent / "4_HESS_infiltration_submitted/HESS_infiltration_v1/data/obs_utc.csv"

tmp = Path(tempfile.mkdtemp())
ob = pd.read_csv(HESS).pivot(index="h", columns="gauge", values="Q")
for g in ("Steinsel", "Pfaffenthal", "Livange", "Hesperange"):
    pd.DataFrame({"Observed": ob[g].reindex(range(0, 97, 6)).values}).to_csv(tmp / f"{g.lower()}_merged.csv", index=False)
m = pd.read_csv(ROOT / "results/figures/metrics_flood_gauges_v5_utc.csv")
m = m.rename(columns={"pde": "pde_pct"})
m["forcing"] = m["forcing"].replace({"optimised": "v5 optimised"})
m.to_csv(tmp / "metrics_flood_gauges_v5.csv", index=False)

src = (HERE / "11_paper_figures.py").read_text()
src = src.replace('if __name__ == "__main__":', 'if False:')
ns = {"__file__": str(HERE / "11_paper_figures.py"), "__name__": "figs"}
exec(compile(src, "11_paper_figures.py", "exec"), ns)
ns["PGF"] = tmp
orig_read = pd.read_csv
ns["pd"].read_csv = lambda p, *a, **k: orig_read(tmp / "metrics_flood_gauges_v5.csv", *a, **k) \
    if str(p).endswith("metrics_flood_gauges_v5.csv") else orig_read(p, *a, **k)


def save(fig, name):
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)


ns["save"] = save
ns["fig2"]()

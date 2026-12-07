#!/usr/bin/env python3
"""Flood scores of the initial-state study with the AGE clock corrected (thesis, 19 Nov 2026).

09_flood_gauges.py and 15_flood_1km_radar.py compare the simulated discharge with the AGE records as stamped. AGE
stamps in UTC+1 all year, so the observations sit one hour late. Here the observations are the clock-corrected
hourly means of the infiltration study (HESS data/obs_utc.csv: one hour subtracted, averaged over each UTC hour),
taken at the 17 six-hourly model times. Simulated discharge, gauges, metrics and bootstrap are unchanged:
- NSE, modified KGE per gauge; peak error against the hourly observed peak; timing against the hourly peak time;
- paired gain in gauge-mean NSE (optimised minus control): moving-block bootstrap, blocks of 4 six-hourly values,
  5000 replicates, seed 1, the same indices for both runs, the observations and all four gauges; 2.5-97.5 percentiles.
Writes results/figures/metrics_flood_gauges_v5_utc.csv and prints the gauge means.
"""
from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HESS = ROOT.parent / "4_HESS_infiltration_submitted/HESS_infiltration_v1/data/obs_utc.csv"
R = ROOT / "results/hpc/flood"
CFG = json.load(open(ROOT / "configs/targets.json"))
G = ("Steinsel", "Pfaffenthal", "Livange", "Hesperange")
H6 = list(range(0, 97, 6))
ob = pd.read_csv(HESS).pivot(index="h", columns="gauge", values="Q")
OBS = {g: ob[g].reindex(H6).values for g in G}
PEAK = {g: ob[g].loc[0:96].max() for g in G}
PEAK_H = {g: ob[g].loc[0:96].idxmax() for g in G}

nse = lambda s, o: 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(s, o):
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2 + ((s.std() / s.mean()) / (o.std() / o.mean()) - 1) ** 2)


def lead_days(t0):
    return round(((datetime.fromisoformat(CFG["alzette_2021"]["valid"][0]) - timedelta(hours=6)) - t0).total_seconds() / 86400, 2)


def sim(fd):
    f = fd / "station_Q.csv" if (fd / "station_Q.csv").exists() else fd / "results/station_Q.csv"
    q = pd.read_csv(f)
    return {g: q[f"{g}_Q"].values[:17] for g in G}


def scores(s):
    return {g: dict(nse=nse(s[g], OBS[g]), kge=kge(s[g], OBS[g]), pde=100 * (s[g].max() - PEAK[g]) / PEAK[g],
                    pte=6 * np.argmax(s[g]) - PEAK_H[g]) for g in G}


rows, runs = [], {}
radar = sim(R / "radar025_20210713T12_control")
for g, v in scores(radar).items():
    rows.append(dict(forcing="radar 0.25 deg", lead=np.nan, gauge=g, **v))
for fd in sorted(R.glob("v5lead_*_optimised")):
    d = fd.name.split("_")[1]
    L = lead_days(datetime.strptime(d, "%Y%m%dT%H"))
    runs[L] = (sim(R / f"v5lead_{d}_control"), sim(fd))
    for lab, s in (("control", runs[L][0]), ("optimised", runs[L][1])):
        for g, v in scores(s).items():
            rows.append(dict(forcing=lab, lead=L, gauge=g, **v))
h1 = pd.read_csv(ROOT / "data/flood_1km_radar/flood_1km_radar_no_infiltration.csv")
for case, lab in (("R_1km_6h", "radar 1 km, 6 h"), ("R_1km_5min", "radar 1 km, 5 min")):
    s = {g: h1[(h1.case == case) & (h1.gauge == g)].set_index("h").Q.reindex(H6).values for g in G}
    for g, v in scores(s).items():
        rows.append(dict(forcing=lab, lead=np.nan, gauge=g, **v))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/figures/metrics_flood_gauges_v5_utc.csv", index=False, float_format="%.3f")
means = df.groupby(["forcing", "lead"], dropna=False)[["nse", "kge", "pde", "pte"]].mean()
print("observed hourly peaks (UTC):", {g: round(PEAK[g], 1) for g in G})
print(means.round(2).to_string())

rng = np.random.default_rng(1)
T, B, nb = 17, 4, int(np.ceil(17 / 4))
print("\npaired gain in gauge-mean NSE (optimised - control), 95 % moving-block interval")
for L, (c, o) in sorted(runs.items()):
    gain = np.mean([nse(o[g], OBS[g]) for g in G]) - np.mean([nse(c[g], OBS[g]) for g in G])
    vals = []
    for _ in range(5000):
        idx = np.concatenate([np.arange(st, st + B) for st in rng.integers(0, T - B + 1, nb)])[:T]
        with np.errstate(all="ignore"):
            vals.append(np.mean([nse(o[g][idx], OBS[g][idx]) for g in G]) - np.mean([nse(c[g][idx], OBS[g][idx]) for g in G]))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    print(f"lead {L:4.2f} d: gain {gain:+.2f}  [{np.percentile(vals, 2.5):+.2f}, {np.percentile(vals, 97.5):+.2f}]")
r = means.loc[("radar 0.25 deg", np.nan)] if ("radar 0.25 deg", np.nan) in means.index else means.xs("radar 0.25 deg", level=0).iloc[0]
print("\nshare of the gap to the 0.25 deg radar run closed by the optimised rain:")
for L, (c, o) in sorted(runs.items()):
    mc = df[(df.forcing == "control") & (df.lead == L)][["nse", "pde"]].mean()
    mo = df[(df.forcing == "optimised") & (df.lead == L)][["nse", "pde"]].mean()
    print(f"lead {L:4.2f} d: NSE gap closed {100 * (mo.nse - mc.nse) / (r.nse - mc.nse):.0f} %, "
          f"peak-error gap closed {100 * (mo.pde - mc.pde) / (r.pde - mc.pde):.0f} %")

"""flood-model reference with 1-km radar rain. Scores the LISFLOOD-FP runs in data/flood_1km_radar
exactly as 09_flood_gauges.py scores the runs of the paper (6-h samples from 13 Jul 18 UTC, four gauges, NSE and peak
error against the same observations), and compares with the 0.25 deg radar run of the paper."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
G = ("Steinsel", "Pfaffenthal", "Livange", "Hesperange")
OBS = {g: pd.read_csv(ROOT / f"data/gauges/observed/{g.lower()}_merged.csv")["Observed"].values for g in G}
PEAK = {"Steinsel": 131.5, "Pfaffenthal": 134.5, "Livange": 98.75, "Hesperange": 122.6}   # as 09_flood_gauges.py
nse = lambda s, o: 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)
h = pd.read_csv(ROOT / "data/flood_1km_radar/flood_1km_radar_no_infiltration.csv")
q025 = pd.read_csv(ROOT / "results/hpc/flood/radar025_20210713T12_control/station_Q.csv")
series = {"radar 0.25 deg, 6 h (paper)": lambda g: q025[f"{g}_Q"].values}
for case, lab in [("R_1km_6h", "radar 1 km, 6 h"), ("R_1km_5min", "radar 1 km, 5 min"), ("F_graphcast", "GraphCast (check)")]:
    series[lab] = lambda g, c=case: (h[(h.case == c) & (h.gauge == g)].set_index("h").Q.reindex(range(0, 97, 6)).values)
for lab, f in series.items():
    r = np.array([(nse(f(g)[:17], OBS[g]), 100 * (f(g)[:17].max() - PEAK[g]) / PEAK[g]) for g in G])
    print(f"{lab:28s} NSE {' '.join(f'{x:5.2f}' for x in r[:, 0])} mean {r[:, 0].mean():.2f} | "
          f"peak error {' '.join(f'{x:4.0f}' for x in r[:, 1])} mean {r[:, 1].mean():.0f} %")

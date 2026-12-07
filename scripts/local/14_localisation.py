"""Localisation of the radar rain for the three radar-verified events.
Window basin total (mean over the basin cells, summed over the three 6-h steps), mean over the storm region,
wettest cell, their ratio and the share of storm-region cells above half the wettest cell. Uses configs/targets.json."""
import json
from pathlib import Path
import numpy as np, xarray as xr
ROOT = Path(__file__).resolve().parents[2]
T = json.load(open(ROOT / "configs/targets.json"))
for ev in ["alzette_2021", "vermont_2023", "seoul_2022"]:
    t = T[ev]; d = xr.open_dataset(ROOT / t["truth"]); v = [x for x in d.data_vars if d[x].ndim == 3][0]
    lat = "lat" if "lat" in d.dims else "latitude"; lon = "lon" if "lon" in d.dims else "longitude"
    tot = d[v].sel(time=[np.datetime64(x) for x in t["valid"]]).sum("time", min_count=3)
    basin = float(tot.sel({lat: t["cells"]["lat"], lon: t["cells"]["lon"]}, method="nearest").mean())
    a0, a1, o0, o1 = t["region"]
    reg = tot.where((tot[lat] >= a0) & (tot[lat] <= a1) & (tot[lon] >= o0) & (tot[lon] <= o1), drop=True).values
    reg = reg[np.isfinite(reg)]; mx = reg.max()
    print(f"{ev}: basin {basin:.1f} mm, region mean {reg.mean():.1f}, max cell {mx:.1f}, basin/region {basin/reg.mean():.1f}, "
          f"cells >50% of max {100*(reg > 0.5*mx).mean():.0f}% (n={reg.size})")

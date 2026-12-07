"""Rain-weighted mean longitude/latitude of the window total (the three 6-h accumulations stamped 14 Jul 12, 18 UTC and 15 Jul 00 UTC)
over the storm region (radar target grid, 48.5-51N, 4.5-7.5E) for radar and the WRF physics test runs.
usage: python 20_wrf_rain_centre.py"""
from pathlib import Path
import xarray as xr
ROOT = Path(__file__).resolve().parents[2]
rad = xr.open_dataset(ROOT / "data/radar_target/radar_6h_025deg.nc").precip_6h
RUNS = {"main": ("results/hpc/wrf_cases/P075_ctl", "results/hpc/wrf_cases/P075p_delta", "results/hpc/wrf_cases/P075p_mdelta")}
for k in ["wsm6", "ysu", "kf"]:
    RUNS[k] = tuple(f"results/hpc/rev1/cases/{c}_{k}" for c in ["P075_ctl", "P075p_delta", "P075p_mdelta"])
win = xr.open_dataset(ROOT / RUNS["main"][0] / "rain_025.nc").time.values[3:6]
R = rad.sel(time=win).sum("time")
centre = lambda W: (float((W * W.lon).sum() / W.sum()), float((W * W.lat).sum() / W.sum()))
rx, ry = centre(R); print(f"radar  lon {rx:.3f}  lat {ry:.3f}")
for k, (c, p, m) in RUNS.items():
    out = []
    for f in (c, p, m):
        W = xr.open_dataset(ROOT / f / "rain_025.nc").precip_6h.isel(time=slice(3, 6)).sum("time")
        W = W.sel(lat=R.lat, lon=R.lon, method="nearest").assign_coords(lat=R.lat, lon=R.lon)
        out.append(centre(W)[0])
    print(f"{k:5s} ctl {out[0]:.3f} ({out[0]-rx:+.2f} vs radar)  +d {out[1]-out[0]:+.2f}  -d {out[2]-out[0]:+.2f}")

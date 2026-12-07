"""6-hour radar truth on the GraphCast 0.25 deg grid for the two other-region events.

  stage4  NCEP Stage IV multi-sensor analysis (radar + gauges, RFC quality control), CONUS 6-h files
          st4_conus.YYYYMMDDHH.06h.grb2 (HRAP polar stereographic, ~4.7 km); the file hour is the end of the
          6-h interval. Vermont, 8-12 July 2023. Source: NSF NCAR GDEX d507005 (stage4.202307.tar).
  rrbf    RRBF-KMA radar-gauge merged precipitation, South Korea, 10-min rain rate (mm/h) on a 0.5 km grid
          (Zenodo 10.5281/zenodo.19562910, 202208.tar.gz). Seoul, 4-10 August 2022.

Each 6-h total is averaged over the native pixels whose centres fall in each 0.25 deg cell (same method as
01b_truth_2021_wide.py); cells with fewer than 60 % of the typical pixel count are set to NaN. Time stamps are the
END of each 6-h interval, as for the 2021 radar. Output: data/truth_rev1/<event>_6h_025deg.nc
usage: 13_truth_rev1.py stage4|rrbf
"""
import glob, sys, tarfile
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/truth_rev1/raw"; OUT = ROOT / "data/truth_rev1"


def grid(lat0, lat1, lon0, lon1):
    return np.arange(lat0, lat1 + 1e-6, 0.25), np.arange(lon0, lon1 + 1e-6, 0.25)


def binner(lat2d, lon2d, LAT, LON):
    il = np.floor((lat2d - (LAT[0] - 0.125)) / 0.25).astype(int); jl = np.floor((lon2d - (LON[0] - 0.125)) / 0.25).astype(int)
    ok = (il >= 0) & (il < LAT.size) & (jl >= 0) & (jl < LON.size)
    return (il * LON.size + jl), ok


def cell_mean(flat, ok, field, ncell, min_frac=0.6):
    good = ok & np.isfinite(field) & (field >= 0)
    n = np.bincount(flat[good], minlength=ncell); s = np.bincount(flat[good], weights=field[good], minlength=ncell)
    nall = np.bincount(flat[ok], minlength=ncell); typ = np.median(nall[nall > 0])
    return np.where(n >= min_frac * typ, s / np.maximum(n, 1), np.nan), n


def write(name, times, fields, LAT, LON, npix, src):
    ds = xr.Dataset({"precip_6h": (("time", "lat", "lon"), np.array(fields, np.float32), {"units": "mm"}),
                     "npix": (("lat", "lon"), npix.reshape(LAT.size, LON.size).astype(np.int32))},
                    coords={"time": np.array(times, "datetime64[ns]"), "lat": LAT, "lon": LON},
                    attrs={"source": src, "method": "area mean per 0.25 deg cell; cells < 60 % of typical pixel count = NaN",
                           "time": "end of the 6-h interval"})
    OUT.mkdir(parents=True, exist_ok=True); ds.to_netcdf(OUT / f"{name}_6h_025deg.nc"); print("wrote", name, ds.precip_6h.shape)


def stage4():
    LAT, LON = grid(40.0, 48.0, -78.0, -68.0)
    files = sorted(glob.glob(str(RAW / "stage4/st4_conus.*.06h.grb2")))
    times, fields, flat = [], [], None
    for f in files:
        d = xr.open_dataset(f, engine="cfgrib", backend_kwargs={"indexpath": ""}, decode_timedelta=True)
        if flat is None:
            lon = d.longitude.values; lon = np.where(lon > 180, lon - 360, lon)
            flat, ok = binner(d.latitude.values, lon, LAT, LON)
        tp = d.tp.values.astype(np.float64); tp[tp > 1e4] = np.nan
        m, n = cell_mean(flat, ok, tp, LAT.size * LON.size)
        times.append(np.datetime64(d.valid_time.values)); fields.append(m.reshape(LAT.size, LON.size))
    write("vermont_2023", times, fields, LAT, LON, n, "NCEP Stage IV 6-h (st4_conus), NSF NCAR GDEX d507005")


def rrbf():
    """10-min rain rates, stored as int16; negative = no data. The file's scale_factor (0.1) gives impossible rates (> 1000 mm/h);
    0.01 mm/h per count reproduces the 8 Aug 2022 (KST) daily total at Dongjak (397.7 mm in the 5 x 5 pixels around the
    station, against 381.5 mm observed), so 0.01 is used. file stamps are Korean time (UTC+9, checked against the
    reported Seoul peak of 141.5 mm/h at 20:05-21:05 KST on 8 Aug 2022) and taken as the end of each 10-min interval."""
    from datetime import datetime, timedelta
    LAT, LON = grid(33.0, 39.5, 124.0, 131.0)
    g = xr.open_dataset(RAW / "rrbf/Lat_Lon_Korea_HSR_05km.nc")
    flat, ok = binner(g.lat.values, g.lon.values, LAT, LON)
    times, fields = [], []
    end = datetime(2022, 8, 6, 0)
    while end <= datetime(2022, 8, 11, 0):
        acc, nvalid = 0.0, 0
        for k in range(36):                                            # 36 x 10 min ending at `end`
            t_kst = end - timedelta(minutes=10 * k) + timedelta(hours=9)
            f = RAW / f"rrbf/{t_kst:%Y%m}/{t_kst:%d}/Radar_Gauge_RRBF_{t_kst:%Y%m%d%H%M}.nc"
            raw = xr.open_dataset(f, mask_and_scale=False).RR.values.astype(np.float64)
            rr = np.where(raw >= 0, raw * 0.01, np.nan)
            acc = acc + rr / 6.0; nvalid += 1                           # mm/h over 10 min -> mm
        m, n = cell_mean(flat, ok, acc, LAT.size * LON.size)
        times.append(np.datetime64(end)); fields.append(m.reshape(LAT.size, LON.size)); end += timedelta(hours=6)
    write("seoul_2022", times, fields, LAT, LON, n, "RRBF-KMA radar-gauge merged 10-min (Zenodo 10.5281/zenodo.19562910)")


if __name__ == "__main__":
    {"stage4": stage4, "rrbf": rrbf}[sys.argv[1]]()

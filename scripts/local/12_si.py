"""Supplementary material of Paper A: Fig. S1 (optimised change) and Tables S1-S3 as LaTeX.

Fig. S1: change at t0 in 850-hPa humidity and temperature and 500-hPa geopotential height, Alzette runs at
0.75, 1.75 and 2.75 days. Table S1: per basin and lead, GraphCast and optimised rain, fit, convergence, size,
6-h reset. Table S2: GraphCast-ECMWF ensemble agreement, 2021 storm. Table S3: per-gauge flood metrics.
Outputs: manuscript/figures/figS1_increment.pdf, manuscript/si_tables.tex
"""
import importlib.util, json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("f", Path(__file__).parent / "11_paper_figures.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
RUNS, R, FIG = F.RUNS, F.R, F.FIG

# ── Fig. S1 ──
leads = [("20210713T12", "0.75 d"), ("20210712T12", "1.75 d"), ("20210711T12", "2.75 d")]
fields = [("specific_humidity", 850, 1e3, "Δq 850 hPa (g kg$^{-1}$)", 1.5), ("temperature", 850, 1, "ΔT 850 hPa (K)", 0.4),
          ("geopotential", 500, 1 / 9.80665, "ΔZ 500 hPa (m)", 0.4)]
# ERA5 control fields at the three initialisations (contours), from scripts/hpc/rev1_s1_control.sbatch
era = xr.open_dataset(R / "rev1/s1_control.grib", engine="cfgrib", backend_kwargs={"indexpath": ""}, decode_timedelta=False)
era = era.assign_coords(longitude=np.where(era.longitude > 180, era.longitude - 360, era.longitude)).sortby("longitude")
era = era.sel(latitude=slice(75, 22), longitude=slice(-48, 38))
ctl = {"specific_humidity": ("q", 1e3, np.arange(2, 20, 3)), "temperature": ("t", 1, np.arange(250, 310, 4)),
       "geopotential": ("z", 1 / 9.80665, np.arange(5000, 6000, 60))}
fig, axs = plt.subplots(3, 3, figsize=(F.W2, 165 * F.MM), constrained_layout=True)
for i, (d, lab) in enumerate(leads):
    inc = xr.open_dataset(RUNS / f"v5lead_{d}/increment.nc").isel(time=-1)
    lon = inc.lon.values; inc = inc.assign_coords(lon=np.where(lon > 180, lon - 360, lon)).sortby("lon")
    for j, (v, lev, sc, name, vmax) in enumerate(fields):
        ax = axs[i, j]; x = inc[v].sel(level=lev) * sc
        pc = ax.pcolormesh(x.lon, x.lat, x, cmap="RdBu_r" if v != "specific_humidity" else "BrBG", vmin=-vmax, vmax=vmax,
                           shading="auto", rasterized=True)
        cv, csc, clev = ctl[v]; t0 = np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:8]}T12")
        cf = era[cv].sel(time=t0, isobaricInhPa=lev) * csc
        if cv != "z":                                    # q and T: 1-deg Gaussian smoothing, for readable contours only
            from scipy.ndimage import gaussian_filter
            cf = cf.copy(data=gaussian_filter(cf.values, 4))
        cs = ax.contour(cf.longitude, cf.latitude, cf, levels=clev, colors="k", linewidths=0.35)
        ax.clabel(cs, cs.levels[::2], fontsize=4.5, inline=True, fmt="%g")
        ax.add_patch(plt.Rectangle((4.5, 48.5), 3.0, 2.5, fill=False, ec="k", lw=1))   # Alzette storm region
        ax.set_aspect(1 / np.cos(np.deg2rad(50))); ax.set_xlim(-45, 35); ax.set_ylim(25, 72)
        F.panel(ax, "abcdefghi"[3 * i + j], f"{name.split(' (')[0]}, {lab.replace(' d', ' days')}", x=-0.04)
        if j == 0:
            ax.set_ylabel("Latitude (°N)")
        if i == 2:
            ax.set_xlabel("Longitude (°E)")
            cb = fig.colorbar(pc, ax=axs[:, j], orientation="horizontal", shrink=0.8, pad=0.02)
            cb.set_label(name); cb.ax.tick_params(labelsize=6)
F.save(fig, "figS1_increment")

# ── Table S1 ──
era = pd.read_csv(R / "era5_6h_test.csv").groupby("target")[["graphcast_6h", "era5", "truth"]].sum()
rows = []


def ctl_corr(tg, pre, t0):
    """Pattern correlation of GraphCast's own (control) 6-h rain with radar over the storm region and window."""
    c = F.CFG[tg]; v = [np.datetime64(x) for x in c["valid"]]; reg = c["region"]
    tr = xr.open_dataset(ROOT / c["truth"]).precip_6h.sel(time=v).sel(lat=slice(reg[0], reg[1]), lon=slice(reg[2], reg[3]))
    f = xr.open_dataset(RUNS / f"{pre}_{t0:%Y%m%dT%H}/rain_control_vs_optimised.nc").rain_control.sel(time=v)
    f = f.sel(lat=tr.lat, lon=tr.lon, method="nearest").values; t = tr.values; m = np.isfinite(f) & np.isfinite(t)
    return float(np.corrcoef(f[m], t[m])[0, 1])


for tg, (name, pre) in F.BASINS.items():
    g = F.gc_runs(tg, pre); g = g[g.lead <= 3.0]
    ceil = 100 * era.loc[tg, "graphcast_6h"] / era.loc[tg, "truth"]
    for r in g.itertuples():
        r_ctl = ctl_corr(tg, pre, r.t0)
        rows.append(f"{name} & {r.lead:.2f} & {r.ctl:.0f} & {r.opt:.0f} & {r_ctl:.2f} & {r.r_win:.2f} & {r.chi2:.2f} & {r.grad_ratio:.2f} & "
                    f"{np.sqrt(2 * r.Jb):.1f} & {ceil:.0f} \\\\")
t1 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{Optimisation results, 0.75--2.75 days.} Basin rain (\\% of radar) "
      "from ERA5 and from the optimised state; pattern correlation with radar over the storm region from ERA5 and from the optimised state; normalised misfit $2J_o/N$; final over initial "
      "gradient norm; $\\lVert z\\rVert$; GraphCast 6-h forecasts from ERA5 summed over the window (\\% of radar), the "
      "six-hour reset reference. At 1.75 days the Alzette value is 84, 81 and 73\\% for $r$ = 2, 4 and 8~mm.}\n"
      "\\begin{tabular}{lrrrrrrrrr}\\toprule\nBasin & Lead (d) & GraphCast & Optimised & \\shortstack{Corr.\\\\GraphCast} & \\shortstack{Corr.\\\\optimised} & $2J_o/N$ & $|g|/|g_0|$ & "
      "$\\lVert z\\rVert$ & 6-h reset \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\label{tab:s1}\\end{table}\n")

# ── Table S2 ──
e = pd.read_csv(ROOT / "results/figures/ensicv5_event_stats.csv")
fmt = lambda p: f"{p:.4f}"
rows = []
for test, lab in [("paired GC~IFS", "GraphCast vs ECMWF rain"), ("proj->IFS", "projection on $\\delta$ vs ECMWF rain")]:
    for L in ("PRIMARY 1.75+2.75", "0.75 d", "1.75 d", "2.75 d"):
        r = e[(e.test == test) & (e.leads == L)].iloc[0]
        cells = " & ".join(f"{r[f'r_{u}']:.2f} ({fmt(r[f'p_{u}'])})" for u in ("2021", "Boris", "Valencia"))
        rows.append(f"{lab} & {L.replace('PRIMARY ', '').replace(' d', '')} & {cells} \\\\")
t2 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{GraphCast and the ECMWF ensemble (exploratory).} Mean Spearman "
      "correlation between GraphCast started from ERA5 plus each of the 50 ECMWF initial perturbations and the same ECMWF "
      "member, and between each perturbation's projection on the optimised change and that member's ECMWF rain; unadjusted one-sided "
      "permutation $p$ in brackets (10\\,000 joint member shuffles). Storm Boris and the Valencia floods (2024) use the same "
      "method with IMERG rainfall (for Boris at 10--12 September with $r = 6$~mm); lead times are relative to each event's window.}\n\\begin{tabular}{llccc}\\toprule\nTest & Lead (d) & July 2021 & Boris & Valencia \\\\\\midrule\n"
      + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\label{tab:s2}\\end{table}\n")

# ── Table S3 ──
m = pd.read_csv(ROOT / "results/figures/metrics_flood_gauges_v5.csv")
m["forcing"] = m.forcing.map({"control": "GraphCast", "v5 optimised": "Optimised"}).fillna("Radar")
rows = []
for r in m[~(m.lead > 3.0)].sort_values(["forcing", "lead", "gauge"]).itertuples():  # flood: Table S3
    L = "--" if np.isnan(r.lead) else f"{r.lead:.2f}"
    rows.append(f"{r.forcing} & {L} & {r.gauge} & {r.nse:.2f} [{r.nse_lo:.2f}, {r.nse_hi:.2f}] & {r.kge:.2f} & "
                f"{r.peak_m3s:.0f} & {r.pde_pct:.0f} \\\\")
t3 = ("{\\small\n\\begin{longtable}{llllrrr}\n\\caption{\\textbf{Flood metrics per gauge.} NSE with 95\\% bias-corrected and accelerated (BCa) moving-block bootstrap "
      "interval, modified KGE, simulated peak and peak error. Observed peaks: Steinsel 131.5, Pfaffenthal 134.5, Livange 98.8, "
      "Hesperange 122.6~m$^3$~s$^{-1}$.}\\label{tab:s3}\\\\\\toprule\nForcing & Lead (d) & Gauge & NSE & KGE & Peak & Error (\\%) "
      "\\\\\\midrule\\endhead\n" + "\n".join(rows) + "\n\\bottomrule\\end{longtable}}\n")
# ── Table S4 ──
rows = []
for d, L in [("20210713T12", "0.75"), ("20210712T12", "1.75"), ("20210711T12", "2.75")]:
    b = json.load(open(RUNS / f"v5balance_{d}/balance_summary.json")); v = b["variants"]
    for k, lab in [("control", "GraphCast"), ("optimised", "optimised"), ("balanced_geopotential", "balanced $\\Delta\\phi$"),
                   ("no_geopotential", "no $\\Delta\\phi$")]:
        x = v[k]; rows.append(f"{L if k == 'control' else ''} & {lab} & {x['basin_pct']:.1f} & {x['window_corr']:.2f} & "
                              f"{x['rmse']['z500']:.1f} & {x['rmse']['t850']:.2f} & {x['rmse']['msl']:.2f} \\\\")
t4 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{Hydrostatic balance and large-scale error} (Alzette optimisations). "
      "Balanced $\\Delta\\phi$: geopotential change recomputed from the temperature, humidity and sea-level-pressure changes; the "
      "optimised geopotential change is 5--8\\% of the balanced one (norm ratio 0.05, 0.08, 0.08). RMSE against ERA5 at the target times over 40--60$^\\circ$N, "
      "10$^\\circ$W--20$^\\circ$E (not used in the optimisation). At 2.75 days the changes fitted to the 19 alternative rainfall patterns give Z500 "
      "13.2--18.6~m (median 14.2; 18 below the control), T850 0.96--1.14~K and MSLP 0.73--1.07~hPa.}\n\\begin{tabular}{llrrrrr}\\toprule\nLead (d) & Initial state & "
      "Rain (\\%) & Corr. & Z500 (m) & T850 (K) & MSLP (hPa) \\\\\\midrule\n" + "\n".join(rows)
      + "\n\\bottomrule\\end{tabular}\\label{tab:s4}\\end{table}\n")
# ── Table S5: WRF process diagnosis ──
dg = json.load(open(R / "wrf_diag/wrf_diagnosis.json")); rows = []
names = {"P075_ctl": "Control", "P075d_delta": "$+\\delta$", "P075d_null01": "Best random change"}
for c, lab in names.items():
    for r in dg[c]:
        if r["time"][:13] in ("2021-07-13_12", "2021-07-14_06", "2021-07-14_12", "2021-07-14_18", "2021-07-15_00"):
            rr = "--" if r["rain6h"] is None else f"{r['rain6h']:.1f}"
            rows.append(f"{lab if r['time'].startswith('2021-07-13') else ''} & {r['time'][5:13].replace('_', ' ')} UTC & {rr} & "
                        f"{r['tcwv']:.1f} & {r['vimfc']:.1f} & {r['wspd850']:.1f} & {r['mslp_min']:.1f} & "
                        f"{r['z500_lat']:.1f}$^\\circ$N {r['z500_lon']:.1f}$^\\circ$E \\\\")
t5 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{WRF process diagnosis}, 0.75 days ahead, averaged over 49--51.5$^\\circ$N, "
      "4.5--8$^\\circ$E: 6-h rain ending at the time shown, column water vapour (TCWV), moisture-flux convergence integrated from the "
      "surface to 500~hPa (VIMFC, mm per 6~h), 850-hPa wind speed, minimum sea-level pressure over 45--55$^\\circ$N, 0--15$^\\circ$E and "
      "the position of the 500-hPa cut-off low centre.}\n\\setlength{\\tabcolsep}{4pt}\\footnotesize\n\\begin{tabular}{llrrrrrl}\\toprule\nRun & Time & Rain (mm) & TCWV (mm) & VIMFC & "
      "Wind 850 (m s$^{-1}$) & MSLP min (hPa) & 500-hPa low \\\\\\midrule\n" + "\n".join(rows)
      + "\n\\bottomrule\\end{tabular}\\label{tab:s5}\\end{table}\n")
t1 = t1.replace('\\begin{tabular}{lrrrrrrrrr}', '\\setlength{\\tabcolsep}{3.5pt}\\begin{tabular}{lrrrrrrrrr}')
t3 = t3.replace('\\endhead', '\\endfirsthead\nForcing & Lead (d) & Gauge & NSE & KGE & Peak & Error (\\%) \\\\\\midrule\\endhead')
t5 = t5.replace('Rain (mm)', '\\shortstack{Rain\\\\(mm)}')
t5 = t5.replace('TCWV (mm)', '\\shortstack{TCWV\\\\(mm)}')
t5 = t5.replace('Wind 850 (m s$^{-1}$)', '\\shortstack{Wind 850\\\\(m s$^{-1}$)}')
t5 = t5.replace('MSLP min (hPa)', '\\shortstack{MSLP min\\\\(hPa)}')
# ── Table S6: WRF physics sensitivity (scripts/wrf/rev1_physics.sbatch) ──
W = R / "wrf_cases"; W6 = R / "rev1/cases"; B3 = ("alzette_2021", "ahr_2021", "vesdre_2021"); rows = []
for v, lab in [("base", "Main (GF, ACM2, Thompson)"), ("kf", "Kain--Fritsch convection"), ("ysu", "YSU boundary layer"),
               ("wsm6", "WSM6 microphysics")]:
    for src, run in [("P075_ctl", "Control"), ("P075p_delta", "$+\\delta$"), ("P075p_mdelta", "$-\\delta$")]:
        f = (W / src / "rain_summary.json") if v == "base" else (W6 / f"{src}_{v}" / "rain_summary.json")
        x = json.load(open(f))
        rows.append(f"{lab if src == 'P075_ctl' else ''} & {run} & " + " & ".join(f"{x[b]['pct']:.0f}" for b in B3)
                    + f" & {np.mean([x[b]['window_r'] for b in B3]):.2f} \\\\")
t6 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{WRF physics sensitivity}, 0.75 days ahead. The control and the runs with "
      "the optimised change ($+\\delta$) and the reversed change ($-\\delta$), rerun from the same initial and boundary files with one scheme "
      "changed at a time. Basin rain in \\% of radar and mean pattern correlation with radar (Corr.) over the three basins' storm regions. "
      "A repeated control in the main configuration gives identical rainfall; the other rows of the main configuration are the runs of Fig. 4.}\n\\begin{tabular}{llrrrr}\\toprule\nConfiguration & Run & Alzette & Ahr & "
      "Vesdre & Corr. \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\label{tab:s6}\\end{table}\n")
# ── Table S7: other events: two radar events (pre-specified) and two satellite-target events ──
def ev_rows(tg, name, runs):
    c = F.CFG[tg]; valid = [np.datetime64(x) for x in c["valid"]]; reg = c["region"]; out = []
    w0 = valid[0] - np.timedelta64(6, "h")
    tr_f = xr.open_dataset(ROOT / c["truth"]).precip_6h.sel(time=valid).sel(lat=slice(reg[0], reg[1]), lon=slice(reg[2], reg[3]))
    for k, run in enumerate(runs):
        sm = json.load(open(RUNS / run / "summary.json")); tr = sum(sm["truth_basin_mm"]); cv = sm["convergence"]
        rr = xr.open_dataset(RUNS / run / "rain_control_vs_optimised.nc").sel(time=valid)
        ctl = 100 * float(rr.basin_control.sum()) / tr; opt = 100 * float(rr.basin_optimised.sum()) / tr
        rc = []
        for v in ("rain_control", "rain_optimised"):
            f = rr[v].sel(lat=tr_f.lat, lon=tr_f.lon, method="nearest").values; t = tr_f.values; m = np.isfinite(f) & np.isfinite(t)
            rc.append(np.corrcoef(f[m], t[m])[0, 1])
        lead = (w0 - np.datetime64(sm["t0"].replace(" ", "T"))) / np.timedelta64(1, "D")
        rec = "--" if (ctl >= 100 or opt > 100) else f"{100 * (opt - ctl) / (100 - ctl):.0f}"
        beyond = 100 * max(sm["share_beyond_1sigma"].values()); dag = "$^\\dagger$" if cv["grad_ratio"] > 0.19 else ""
        out.append(f"{name if k == 0 else ''} & {lead:.2f} & {ctl:.0f} & {opt:.0f}{dag} & {rec} & {rc[0]:.2f} & {rc[1]:.2f} & "
                   f"{cv['chi2_per_obs']:.2f} & {np.sqrt(2 * cv['Jb_final']):.1f} & {beyond:.1f} & {cv['grad_ratio']:.2f} \\\\")
    return out


def runs_of(prefix):
    return sorted((d.name for d in RUNS.glob(f"{prefix}_*")), reverse=True)


rows = ev_rows("vermont_2023", "Vermont", runs_of("v5vermont")) + ev_rows("seoul_2022", "Seoul", runs_of("v5seoul")) \
    + ["\\midrule"] + ev_rows("boris_2024", "Boris", ["v5boris_r6_20240912T12", "v5boris_r6_20240911T12", "v5boris_r6_20240910T12"]) \
    + ev_rows("valencia_2024", "Valencia", ["v5valencia_20241028T12", "v5valencia_20241027T12", "v5valencia_20241026T12"])
t7 = ("\\begin{table}[htbp]\\centering\\small\n\\caption{\\textbf{Other events.} Radar targets, chosen before any forecast was examined and optimised with the settings of the "
      "main study: Vermont, USA (window 10 July 06 UTC -- 11 July 00 UTC 2023, NCEP Stage IV) and Seoul, "
      "South Korea (8 August 00--18 UTC 2022, RRBF-KMA radar--gauge analysis). Satellite targets (exploratory; different windows "
      "and regions, so sizes of change are not comparable): Storm Boris (window 13--15 September 2024, $r = 6$~mm) and the Valencia floods "
      "(29--30 October 2024), with IMERG. Basin rain in \\% of the target from ERA5 and "
      "from the optimised state; deficit recovered (-- where GraphCast or the optimised forecast exceeds the target); pattern correlation with the "
      "target over the storm region; normalised misfit; $\\lVert z\\rVert$; largest share of grid-point values of any field where the change "
      "exceeds one ensemble standard deviation (\\%; 2021: below 3.5\\%); "
      "final over initial gradient norm. $^\\dagger$Not converged by the July 2021 standard (final gradient above 19\\% of the initial). "
      "Leads are from initialisation to the start of each window. For Valencia the optimised basin rain moved away from the target at 0.75 and 2.75 days while the pattern correlation rose; the cost is computed over the storm region, not the basin.}\n"
      "\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lrrrrrrrrrr}\\toprule\nEvent & Lead (d) & GraphCast & Optimised & Deficit & \\shortstack{Corr.\\\\GraphCast} & "
      "\\shortstack{Corr.\\\\optimised} & $2J_o/N$ & $\\lVert z\\rVert$ & $>1\\sigma$ & $|g|/|g_0|$ \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\label{tab:s7}\\end{table}\n")
# order of first citation in the main text: optimisation, flood, balance, ensemble, other events, WRF diagnosis, WRF physics
(ROOT / "manuscript/si_tables.tex").write_text(t1 + "\n" + t3 + "\n\\clearpage\n" + t4 + "\n" + t2 + "\n" + t7 + "\n" + t5 + "\n" + t6)
print("wrote si_tables.tex")

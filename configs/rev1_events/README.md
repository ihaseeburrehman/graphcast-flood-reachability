# other-region events (Vermont 2023, Seoul 2022)

Rules (cells, window, leads) were fixed in `notes/pilot_log.md` before any run; entries `vermont_2023`, `seoul_2022` in
`configs/targets.json`.

1. Radar targets (local): `python scripts/local/13_truth_rev1.py stage4` and `... rrbf`
   (raw: NSF NCAR GDEX d507005 `stage4/stage4.202307.tar`; Zenodo 10.5281/zenodo.19562910 `202208.tar.gz`,
   `Lat_Lon_Korea_HSR_05km.nc`) -> `data/truth_rev1/*_6h_025deg.nc`.
2. ERA5 inputs + EDA spread (ECMWF):
   `sbatch scripts/hpc/prep_event.sbatch vermont_2023 20230707 20230711 20230707/to/20230709`
   `sbatch scripts/hpc/prep_event.sbatch seoul_2022 20220805 20220809 20220805/to/20220807`
3. Optimisations (same flags as the v5 2021 runs): `sbatch scripts/hpc/run_chain.sbatch configs/rev1_events/chain.txt`
   (run in parallel as one-line lists `single_*.txt`).
4. Table S5 (other events): `python scripts/local/12_si.py`.

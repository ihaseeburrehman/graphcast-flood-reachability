#!/bin/bash
# restore the initial and boundary files of the 0.75-day WRF cases from ECFS (scratch was purged).
#SBATCH --job-name=rev1_stage
#SBATCH --qos=nf --account=luuni
#SBATCH --mem=8G --time=06:00:00
#SBATCH --output=/ec/res4/scratch/lux0804/gc_flood_predictability/logs/%x_%j.log
set -euo pipefail
S=/ec/res4/scratch/lux0804/gc_flood_predictability/rev1; mkdir -p $S; cd $S
ecp ec:/lux0804/gc_flood_predictability/wrf_cases.tar .
M=""; for c in P075_ctl P075p_delta P075p_mdelta; do for f in wrfinput_d01 wrfbdy_d01 namelist.input rain_summary.json; do
  M="$M wrf/cases/$c/$f"; done; done
tar -xf wrf_cases.tar $M
rm -f wrf_cases.tar
ls -la wrf/cases/*; echo "== staged $(date +%T)"

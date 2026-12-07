#!/bin/bash
# restore the 2021 inputs needed by gc_optimise_ic.py --mode ensic (scratch purged 10 Nov 2026),
# copying the archive tars to scratch and extracting only the needed members.
#SBATCH --job-name=rev1_restore
#SBATCH --qos=nf --account=luuni
#SBATCH --cpus-per-task=4 --mem=16G --time=12:00:00
#SBATCH --output=/ec/res4/scratch/lux0804/gc_flood_predictability/logs/%x_%j.log
set -euo pipefail
module load ecmwf-toolbox 2>/dev/null || true; which ecat grib_to_netcdf
A=ec:/lux0804/gc_flood_predictability/inputs
BASE=/ec/res4/scratch/lux0804/ai_rerun_2026; G=/ec/res4/scratch/lux0804/gc_flood_predictability
T=$G/archive_tmp/rev1_restore; mkdir -p $T      # temporary copies of the archive tars (archive itself untouched)
get() { [ -s $T/$1.tar ] || ecp ec:/lux0804/gc_flood_predictability/inputs/$1.tar $T/; }
echo "== $(date +%T) ENS initial states 2021"
get ecmwf_ens_ic_operational; tar -x -f $T/ecmwf_ens_ic_operational.tar -C $G ens_ic/2021_cf_pl.grib ens_ic/2021_pf_pl.grib ens_ic/2021_cf_sfc.grib ens_ic/2021_pf_sfc.grib
echo "== $(date +%T) EDA spread + early PL"
get era5_eda_spread_and_pl_early; tar -x -f $T/era5_eda_spread_and_pl_early.tar -C $G era5/era5_eda_spread_pl.grib era5/era5_eda_spread_sfc.grib era5/era5_pl_0707_0711.grib
echo "== $(date +%T) flood-window PL"
get era5_2021_floodwindow_pl; tar -x -f $T/era5_2021_floodwindow_pl.tar -C $BASE data/2021_floodwindow/era5_mars/era5_pl.nc
echo "== $(date +%T) event SL"
get era5_2021_event_sl; tar -x -f $T/era5_2021_event_sl.tar -C $BASE data/2021_event/era5_mars/era5_sl_instant.grib
cd $BASE/data/2021_event/era5_mars && [ -s era5_sl_instant.nc ] || grib_to_netcdf -k 4 -d 1 -o era5_sl_instant.nc era5_sl_instant.grib
ls -la $G/ens_ic $G/era5/*.grib $BASE/data/2021_floodwindow/era5_mars $BASE/data/2021_event/era5_mars
echo "== done $(date +%T)"

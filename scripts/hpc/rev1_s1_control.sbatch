#!/bin/bash
# ERA5 control fields at the three initialisations (Fig. S1 contours): q and T at 850 hPa, z at 500 hPa.
#SBATCH --job-name=rev1_s1
#SBATCH --qos=nf --account=luuni
#SBATCH --mem=16G --time=03:00:00
#SBATCH --output=/ec/res4/scratch/lux0804/gc_flood_predictability/logs/%x_%j.log
set -euo pipefail
module load ecmwf-toolbox
S=/ec/res4/scratch/lux0804/gc_flood_predictability/rev1; mkdir -p $S; cd $S
G=/ec/res4/scratch/lux0804/ai_rerun_2026/data/2021_event/era5_mars/era5_pl.grib
grib_copy -w dataDate=20210711/20210712/20210713,dataTime=1200,level=500/850,shortName=z/t/q $G s1_control.grib
grib_ls -p dataDate,dataTime,shortName,level s1_control.grib | tail -12

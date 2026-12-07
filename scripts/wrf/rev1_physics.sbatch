#!/bin/bash
# rerun a 0.75-day WRF case (control, +delta or -delta) with one physics scheme changed.
# The archived wrfinput/wrfbdy (after real.exe, soil fix and reference soil) are reused, so only the scheme differs.
# usage: sbatch rev1_physics.sbatch <source case> <variant: base|kf|ysu|wsm6>
#SBATCH --job-name=rev1_phys
#SBATCH --qos=np --account=luuni
#SBATCH --nodes=1 --ntasks=128 --time=08:00:00
#SBATCH --output=/ec/res4/scratch/lux0804/gc_flood_predictability/logs/%x_%j.log
set -euo pipefail
source /ec/res4/hpcperm/lux0804/gc_flood_predictability/code/scripts/wrf/wrf_env.sh
SRC=$1 V=$2; PY=/usr/local/apps/ai-models/0.49/env-jax/bin/python
S=/ec/res4/scratch/lux0804/gc_flood_predictability/rev1; C=$S/cases/${SRC}_$V; rm -rf $C; mkdir -p $C; cd $C
for f in $WRFRUN/*; do b=$(basename $f); case $b in namelist.input|wrfinput*|wrfbdy*|wrfout*|rsl.*) ;; *) ln -sf $f . ;; esac; done
cp $S/wrf/cases/$SRC/wrfinput_d01 $S/wrf/cases/$SRC/wrfbdy_d01 .
cp $S/wrf/cases/$SRC/namelist.input namelist.input
case $V in
  base) ;;
  kf)   sed -i -E 's/cu_physics *= *[0-9]+/cu_physics = 1/' namelist.input ;;        # Kain-Fritsch convection
  ysu)  sed -i -E 's/bl_pbl_physics *= *[0-9]+/bl_pbl_physics = 1/' namelist.input ;;  # YSU boundary layer
  wsm6) sed -i -E 's/mp_physics *= *[0-9]+/mp_physics = 6/' namelist.input ;;         # WSM6 microphysics
  *) echo "unknown variant $V"; exit 1 ;;
esac
grep -E "mp_physics|bl_pbl|cu_physics" namelist.input
echo "== $SRC $V $(date +%T)"
mpiexec -n $SLURM_NTASKS ./wrf.exe; tail -2 rsl.error.0000
grep -q "SUCCESS COMPLETE WRF" rsl.error.0000 && echo "== WRF OK $(date +%T)"
$PY $CODE/scripts/wrf/wrf_rain.py $C
mkdir -p logs; mv rsl.* logs/

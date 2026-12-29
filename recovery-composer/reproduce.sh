#!/usr/bin/env bash
# Use an isolated job directory. No local branches, traces or fitted artifacts go into Git.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PANDA_LIFT_HDF5:?Supply the absolute path of a local Lift PH low_dim_v15.hdf5}"
case "$PANDA_LIFT_HDF5" in /*) ;; *) echo 'Use an absolute path';exit 2;;esac
base=$(mktemp -d "${TMPDIR:-/tmp}/panda-7f.XXXXXXXX")
printf 'Experiment output: %s\n' "$base/recovery-composer"
mkdir "$base"/{recovery-composer,recovery-horizon}
cp "$here"/*.py "$base/recovery-composer/"
cp "$here"/../recovery-horizon/{bridge_e,optical_e,servo_e,scheduler_e}.py "$base/recovery-horizon/"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
cd "$base/recovery-composer"
python -m unittest discover -v
python -c 'import platform_f, bridge_e; bridge_e.lift_path()'
run_batch() {
  local stage=$1 tag=$2 w pid status=0
  local -a jobs=()
  mkdir "$tag"
  for w in 0 1 2 3;do
    if [[ "$stage" == twins ]];then
      python -u twins_f.py "$w" >"$tag/$w.log" 2>&1 &
    else
      python -u trial_f.py "$w" "$tag" "$stage" >"$tag/$w.log" 2>&1 &
    fi
    jobs+=("$!")
  done
  for pid in "${jobs[@]}";do wait "$pid" || status=1;done
  return "$status"
}
python design_f.py bank
run_batch bank bank1
python audit_f.py bank1 --bank >bank_audit.json
python fit_f.py bank1 fit1
python fit_f.py bank1 fit2
for f in model.npz history.json train.json val.json ledger.json;do cmp "fit1/$f" "fit2/$f";done
python check_fit_f.py >fit_audit.json
python design_f.py eval
python twins_f.py init
sha256sum ./*.py fit1/* ./*plan.json >evaluation.sha256
run_batch eval eval1
run_batch stress stress1
run_batch twins twins1
sha256sum --quiet -c evaluation.sha256
python audit_f.py eval1 >eval_audit.json
python audit_f.py stress1 --stress >stress_audit.json
python audit_twins.py >twins_audit.json
python report_f.py eval1 stress1 >metrics.json
python diagnose_f.py >diagnostics.json
python twins_report.py >twins_metrics.json
python replay_f.py bank1 eval1 stress1 >replay.json
python report.py metrics.json twins_metrics.json

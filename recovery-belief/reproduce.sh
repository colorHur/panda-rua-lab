#!/usr/bin/env bash
# All generated images, trajectories and fitted models stay in a new temporary workspace.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PANDA_LIFT_HDF5:?Supply a local Lift PH low_dim_v15.hdf5 absolute path}"
case "$PANDA_LIFT_HDF5" in /*) ;; *) echo "Use an absolute asset path";exit 2;; esac
root=$(mktemp -d "${TMPDIR:-/tmp}/panda-7g.XXXXXXXX")
printf 'New local workspace: %s\n' "$root"
mkdir "$root"/{recovery-horizon,recovery-composer,recovery-belief}
cp "$here"/../recovery-horizon/{bridge_e,optical_e,servo_e,scheduler_e}.py "$root/recovery-horizon/"
cp "$here"/../recovery-composer/*.py "$root/recovery-composer/"
cp "$here"/*.py "$root/recovery-belief/"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
run_batch() {
  local driver=$1 stage=$2 tag=$3 w pid status=0
  local -a jobs=()
  mkdir "$tag"
  for w in 0 1 2 3;do
    python -u "$driver" "$w" "$tag" "$stage" >"$tag/$w.log" 2>&1 &
    jobs+=("$!")
  done
  for pid in "${jobs[@]}";do wait "$pid" || status=1;done
  return "$status"
}
cd "$root/recovery-belief"
python -m unittest discover -v
python -c 'import shared_g, platform_f, bridge_e; bridge_e.lift_path()'
mkdir legacy
if [[ -n "${FROZEN_7F:-}" ]];then
  case "$FROZEN_7F" in /*) ;; *) echo "Use an absolute model path";exit 2;; esac
  cp "$FROZEN_7F" legacy/model.npz
  echo '6f6dba6696b7de1a5fa68544f40fb72d4fdb109a9ae030b82609153fb6bd5544  legacy/model.npz' | sha256sum -c -
else
  (
    cd "$root/recovery-composer"
    python design_f.py bank
    run_batch trial_f.py bank bank1
    python audit_f.py bank1 --bank >bank_audit.json
    python fit_f.py bank1 fit1
    python check_fit_f.py >fit_audit.json
    cp fit1/model.npz "$root/recovery-belief/legacy/"
  )
fi
python design_g.py bank
run_batch trial_g.py bank bank1
python audit_g.py bank >bank_audit.json
python fit_g.py bank1 fit1
python fit_g.py bank1 fit2
for f in model.npz history.json train.json val.json ledger.json;do cmp "fit1/$f" "fit2/$f";done
python audit_g.py fit >fit_audit.json
python design_g.py eval
sha256sum *.py ../recovery-composer/*.py ../recovery-horizon/*.py fit1/* legacy/* *_plan.json >frozen.sha256
run_batch trial_g.py eval eval1
run_batch trial_g.py stress stress1
run_batch forks_g.py forks forks1
run_batch drift_g.py drift drift1
sha256sum --quiet -c frozen.sha256
python audit_g.py eval >eval_audit.json
python audit_legacy.py >legacy_audit.json
python audit_g.py stress >stress_audit.json
python report_g.py >metrics.json
python explain_g.py >decisions.json
python audit_forks.py >fork_audit.json
python audit_drift.py >drift_audit.json
python replay_g.py >physics.json
python - <<'PYTHON'
import json
from pathlib import Path
from report import report
data = json.loads(Path("metrics.json").read_text())
for field, name in (("forks","fork_audit"),("drift","drift_audit")):
    data[field] = json.loads(Path(name + ".json").read_text())
report(data)
PYTHON

#!/usr/bin/env bash
# Supply the workspace printed by recovery-belief/reproduce.sh, not its source tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
upstream=$(cd "${1:?Pass the local 7G workspace as argument 1}" && pwd)
mode=${2:---full}
case "$mode" in
  --full)
    : "${PANDA_LIFT_HDF5:?Set the local Lift PH asset path first}"
    export PANDA_LIFT_HDF5="$(realpath "$PANDA_LIFT_HDF5")"
    for item in eval1 drift1;do test -d "$upstream/recovery-belief/$item";done
    ;;
  --fit-only) ;;
  *) echo 'Expected --full or --fit-only' >&2; exit 2;;
esac
for item in bank1 bank_plan.json legacy/model.npz fit1/model.npz;do
  test -e "$upstream/recovery-belief/$item" || { echo "Missing 7G $item" >&2; exit 2; }
done
work=$(mktemp -d)
work=$(cd "$work" && pwd)
printf 'New 7H workspace: %s\n' "$work"
for part in recovery-horizon recovery-composer recovery-belief;do
  ln -s "$upstream/$part" "$work/$part"
done
mkdir "$work/recovery-calibration"
cp "$here"/*.py "$work/recovery-calibration/"
cd "$work/recovery-calibration"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
python fit_h.py fit1 >fit1.log
python fit_h.py fit2 >fit2.log
for f in model.npz ledger.json history.json;do cmp "fit1/$f" "fit2/$f";done
python design_h.py
python -m unittest discover -v
sha256sum *.py ../recovery-belief/*.py ../recovery-composer/*.py ../recovery-horizon/*.py \
  fit1/* test_plan.json ../recovery-belief/{fit1,legacy}/model.npz >frozen.sha256
if [[ "$mode" == --fit-only ]];then exit 0;fi
python -c 'import shared_h, bridge_e; bridge_e.lift_path()'
batch() {
  local folder=$1 driver=$2 w pid status=0
  local -a pids=()
  shift 2
  mkdir "$folder"
  for w in 0 1 2 3;do
    python -u "$driver" "$w" "$@" >"$folder/$w.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}";do wait "$pid" || status=1;done
  return "$status"
}
batch eval1 trial_h.py eval
batch stress1 trial_h.py stress
batch forks1 branches_h.py forks
batch prior1 branches_h.py prior
batch ablation1 ablate_h.py
sha256sum --quiet -c frozen.sha256
python audit_h.py eval >eval_audit.json
python audit_h.py stress >stress_audit.json
python report_h.py >metrics.json
python supplementary_h.py >supplement.json
python guard_h.py >guard_audit.json
python validate_branches.py forks >fork_audit.json
python validate_branches.py prior >prior_audit.json
python ablate_h.py audit >ablation_audit.json
python replay_h.py >physics.json
python export_h.py . >evidence.json
python report.py

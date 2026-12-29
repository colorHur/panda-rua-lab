#!/usr/bin/env bash
# Use the workspace produced by the public 7H reproduction (fit-only is enough).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
upstream=$(cd "${1:?Pass the existing 7H workspace root}" && pwd)
mode=${2:---full}
case "$mode" in
  --fit-only) ;;
  --match) archive=$(cd "${3:?Pass the recovery-adaptive directory of a previous 7I run}" && pwd);;
  --full) ;;
  *) echo 'Expected --fit-only, --match or --full' >&2;exit 2;;
esac
for file in recovery-calibration/fit1/model.npz recovery-belief/{legacy/model.npz,fit1/model.npz,bank_plan.json,bank1};do
   test -e "$upstream/$file" || { echo "Missing $file" >&2;exit 2; }
done
if [[ "$mode" != --fit-only ]];then
    : "${PANDA_LIFT_HDF5:?Supply the path to the local Lift PH v1.5 asset}"
    export PANDA_LIFT_HDF5="$(realpath "$PANDA_LIFT_HDF5")"
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/rua-i.XXXXXXXX")
work=$(cd "$work" && pwd)
printf 'New 7I workspace %s\n' "$work"
for part in recovery-horizon recovery-composer recovery-belief recovery-calibration;do
  ln -s "$upstream/$part" "$work/$part"
done
mkdir "$work/recovery-adaptive"
cp "$here"/*_i.py "$work/recovery-adaptive/"
cd "$work/recovery-adaptive"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
python -m unittest discover -v
for f in fit1 fit2;do python fit_i.py "$f" >"$f.log";done
for f in masked_fit masked_fit2;do python mask_i.py fit "$f" >"$f.log";done
for item in model.npz ledger.json history.json;do
    cmp "fit1/$item" "fit2/$item"
    cmp "masked_fit/$item" "masked_fit2/$item"
done
python design_i.py
python -c 'from audit_i import gate_check,isolation;from design_i import evaluation;print(isolation(evaluation()),gate_check())'
sha256sum *.py ../recovery-{horizon,composer,belief,calibration}/*.py fit1/* masked_fit/* test_plan.json \
   ../recovery-belief/{legacy,fit1}/model.npz ../recovery-calibration/fit1/model.npz >frozen.sha256
if [[ "$mode" == --fit-only ]];then exit 0;fi
python -c 'import shared_i,bridge_e;bridge_e.lift_path()'
if [[ "$mode" == --match ]];then
   python -u match_i.py "$archive"
   sha256sum --quiet -c frozen.sha256
   exit 0
fi
for stage in eval stress; do
   mkdir "${stage}1"
   pids=()
   for w in 0 1 2 3;do
     python -u trial_i.py "$w" "$stage" >"${stage}1/$w.log" 2>&1 &
     pids+=("$!")
   done
   failed=0
   for p in "${pids[@]}";do wait "$p" || failed=1; done
   if [[ "$failed" != 0 ]];then exit 1;fi
   python audit_i.py "$stage" >"${stage}_audit.json"
done
python -u mask_i.py simulate >masked.log
python audit_mask_i.py >mask_audit.json
sha256sum --quiet -c frozen.sha256
python report_i.py >metrics.json
python timing_i.py >timing.json
python replay_i.py >physics.json
python export_i.py >evidence.json
python report_i.py --table evidence.json
python chart_i.py evidence.json results.svg

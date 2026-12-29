#!/usr/bin/env bash
# Run in an isolated directory so local images, traces and weights stay outside the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PANDA_LIFT_HDF5:?Set PANDA_LIFT_HDF5 to the absolute path of the Lift PH file}"
case "$PANDA_LIFT_HDF5" in /*) ;; *) echo "Supply an absolute dataset path"; exit 2;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
out=$(mktemp -d "${TMPDIR:-/tmp}/panda-7e.XXXXXXXX")
printf 'Generated files stay in %s\n' "$out"
cp "$here"/*.py "$out/"
cd "$out"
python -m unittest discover -v
python -c 'from bridge_e import lift_path; lift_path()'
python legacy_e.py >reference.log 2>&1
run_batch() {
  local stage=$1 tag=$2 status=0 w pid
  local -a jobs=()
  mkdir "$tag"
  for w in 0 1 2 3;do
    python -u "${3:-run_e.py}" "$w" "$tag" "$stage" >"$tag/$w.log" 2>&1 &
    jobs+=("$!")
  done
  for pid in "${jobs[@]}";do wait "$pid" || status=1;done
  return "$status"
}
python design_e.py bank
run_batch bank bank1
python verify_e.py bank
python fit_e.py bank1 fit1
python design_e.py eval
run_batch eval eval1
python verify_e.py eval
python metrics_e.py eval1 >metrics.json
python budget_curve.py >curve.json
python report.py metrics.json
python edge_e.py init
run_batch edge edge1 edge_e.py
python verify_e.py edge
python edge_report.py edge1 >edge_metrics.json

#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
PYTHON_BIN=${PYTHON_BIN:-python}
METHOD=${METHOD:-enhanced}
DATA_TYPE=${DATA_TYPE:-h1o1}
SPLIT=${SPLIT:-test}
ITER=${ITER:-7000}
HEADLESS=${HEADLESS:-true}

cd "$ROOT"
export PYTHONPATH=.:${PYTHONPATH:-}

if [[ "$#" -gt 0 ]]; then
  samples=("$@")
else
  mapfile -t samples < <(find "data/HO-Tracker/data/${SPLIT}_sample/${DATA_TYPE}" -mindepth 1 -maxdepth 1 -type d -name "pipeline_${METHOD}_*@0" -printf "%f\n" | sort)
fi

echo "Sharpa retarget batch"
echo "ROOT=${ROOT}"
echo "METHOD=${METHOD}"
echo "DATA_TYPE=${DATA_TYPE}"
echo "SPLIT=${SPLIT}"
echo "ITER=${ITER}"

for sample in "${samples[@]}"; do
  sample_dir="data/HO-Tracker/data/${SPLIT}_sample/${DATA_TYPE}/${sample}"
  side=""
  if [[ -f "${sample_dir}/left_hand.pkl" ]]; then
    side="left"
  elif [[ -f "${sample_dir}/right_hand.pkl" ]]; then
    side="right"
  else
    echo "[SKIP] ${sample}: no left_hand.pkl/right_hand.pkl"
    continue
  fi

  echo "[RUN] ${sample} side=${side}"
  if [[ "$HEADLESS" == "true" ]]; then
    "${PYTHON_BIN}" main/dataset/mano2dexhand.py \
      --data_idx "$sample" \
      --side "$side" \
      --dexhand sharpa \
      --headless \
      --iter "$ITER"
  else
    "${PYTHON_BIN}" main/dataset/mano2dexhand.py \
      --data_idx "$sample" \
      --side "$side" \
      --dexhand sharpa \
      --iter "$ITER"
  fi
done

#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
PYTHON_BIN=${PYTHON_BIN:-python}
MODE=${MODE:-train}
METHOD=${METHOD:-enhanced}
DATA_TYPE=${DATA_TYPE:-h1o1}
SPLIT=${SPLIT:-test}
GPU_ID=${GPU_ID:-0}
NUM_ENVS=${NUM_ENVS:-1024}
MAX_ITERATIONS=${MAX_ITERATIONS:-200}
LEARNING_RATE=${LEARNING_RATE:-2e-4}
ACTION_SMOOTH=${ACTION_SMOOTH:-0.4}
EXPERIMENT=${EXPERIMENT:-pipeline_${METHOD}_smoke}
EVAL_TAG=${EVAL_TAG:-${EXPERIMENT}}
SCORE_TAG=${SCORE_TAG:-dump_${EXPERIMENT}_}

cd "$ROOT"
export PYTHONPATH=.:${PYTHONPATH:-}

if [[ "$#" -gt 0 ]]; then
  samples=("$@")
else
  mapfile -t samples < <(find "data/HO-Tracker/data/${SPLIT}_sample/${DATA_TYPE}" -mindepth 1 -maxdepth 1 -type d -name "pipeline_${METHOD}_*@0" -printf "%f\n" | sort)
fi

side_for_sample() {
  local sample="$1"
  local sample_dir="data/HO-Tracker/data/${SPLIT}_sample/${DATA_TYPE}/${sample}"
  if [[ -f "${sample_dir}/left_hand.pkl" && -f "${sample_dir}/right_hand.pkl" ]]; then
    echo "BiH"
  elif [[ -f "${sample_dir}/left_hand.pkl" ]]; then
    echo "LH"
  elif [[ -f "${sample_dir}/right_hand.pkl" ]]; then
    echo "RH"
  else
    echo "UNKNOWN"
  fi
}

run_train() {
  for sample in "${samples[@]}"; do
    side=$(side_for_sample "$sample")
    if [[ "$side" == "UNKNOWN" ]]; then
      echo "[SKIP] ${sample}: cannot infer side"
      continue
    fi
    echo "[TRAIN] ${sample} side=${side}"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "${PYTHON_BIN}" main/rl/train.py \
      task=ResDexHand \
      dexhand=sharpa \
      side="$side" \
      headless=true \
      num_envs="$NUM_ENVS" \
      learning_rate="$LEARNING_RATE" \
      test=false \
      randomStateInit=true \
      dataIndices=[$sample] \
      actionsMovingAverage="$ACTION_SMOOTH" \
      experiment="$EXPERIMENT" \
      max_iterations="$MAX_ITERATIONS"
  done
}

run_rollout() {
  echo "[ROLLOUT] tag=${EVAL_TAG}"
  "${PYTHON_BIN}" main/rl/eval_rollout.py \
    --tag "$EVAL_TAG" \
    --dexhand sharpa \
    --gpu_id "$GPU_ID"
}

run_score() {
  echo "[SCORE] tag=${SCORE_TAG}"
  "${PYTHON_BIN}" main/rl/eval_score.py \
    --tag "$SCORE_TAG" \
    --dexhand sharpa
}

echo "Sharpa train/eval batch"
echo "MODE=${MODE}"
echo "METHOD=${METHOD}"
echo "DATA_TYPE=${DATA_TYPE}"
echo "GPU_ID=${GPU_ID}"
echo "EXPERIMENT=${EXPERIMENT}"

case "$MODE" in
  train) run_train ;;
  rollout) run_rollout ;;
  score) run_score ;;
  all)
    run_train
    run_rollout
    run_score
    ;;
  *)
    echo "Unknown MODE=${MODE}. Use train, rollout, score, or all." >&2
    exit 2
    ;;
esac

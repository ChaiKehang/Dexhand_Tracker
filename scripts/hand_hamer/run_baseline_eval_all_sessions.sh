#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
HAMER_PY=${HAMER_PY:-/root/miniconda3/envs/hamer/bin/python}
RAW_ROOT=${RAW_ROOT:-${ROOT}/outputs/hand_hamer}
FRAME_ROOT=${FRAME_ROOT:-${ROOT}/outputs/hand_hamer}
MASK_ROOT=${MASK_ROOT:-${ROOT}/outputs/hand_hamer}
OUT_ROOT=${OUT_ROOT:-${ROOT}/outputs/hand_hamer_baseline_eval}
HUMAN_DEMO_ROOT=${HUMAN_DEMO_ROOT:-${ROOT}/data/human_demo}
SESSION_FILTER=${SESSION_FILTER:-}
SKIP_DONE=${SKIP_DONE:-true}
LOG_DIR=${LOG_DIR:-${ROOT}/logs/hand_hamer_baseline_eval}

mkdir -p "$OUT_ROOT" "$LOG_DIR"

echo "Baseline raw evaluation batch"
echo "ROOT=$ROOT"
echo "RAW_ROOT=$RAW_ROOT"
echo "FRAME_ROOT=$FRAME_ROOT"
echo "MASK_ROOT=$MASK_ROOT"
echo "OUT_ROOT=$OUT_ROOT"
echo "SKIP_DONE=$SKIP_DONE"

status_csv="${LOG_DIR}/baseline_eval_status_$(date +%Y%m%d_%H%M%S).csv"
echo "session,camera,status,log" > "$status_csv"

find "$RAW_ROOT" -path '*/traj_raw/*/hamer_raw_predictions.npz' | sort | while read -r raw_npz; do
  case "$raw_npz" in */parts/*) continue;; esac
  rel=${raw_npz#"$RAW_ROOT"/}
  if [[ "$rel" == traj_raw/* ]]; then
    tmp=${rel#traj_raw/}
    session=${tmp%%/*}
    tmp=${tmp#*/}
    camera=${tmp%%/*}
    frame_dir="${FRAME_ROOT}/frames/${session}/${camera}"
    mask_dir="${MASK_ROOT}/masks/${session}/${camera}"
  else
    session=${rel%%/*}
    tmp=${rel#*/traj_raw/}
    camera=${tmp%%/*}
    frame_dir="${FRAME_ROOT}/${session}/frames/${camera}"
    mask_dir="${MASK_ROOT}/${session}/masks/${camera}"
  fi
  if [ -n "$SESSION_FILTER" ] && [[ "$session" != *"$SESSION_FILTER"* ]]; then
    continue
  fi

  out_dir="${OUT_ROOT}/${session}/${camera}"
  summary="${out_dir}/baseline_quality_summary.json"
  log="${LOG_DIR}/${session}_${camera}.log"

  if [ "$SKIP_DONE" = "true" ] && [ -f "$summary" ]; then
    echo "SKIP baseline eval ${session}/${camera}"
    echo "${session},${camera},skipped," >> "$status_csv"
    continue
  fi
  if [ ! -d "$frame_dir" ]; then
    echo "MISSING frames: $frame_dir" >&2
    echo "${session},${camera},missing_frames," >> "$status_csv"
    continue
  fi

  echo "RUN baseline eval ${session}/${camera}"
  {
    "$HAMER_PY" "${ROOT}/scripts/hand_hamer/analyze_baseline_raw.py" \
      --raw_npz "$raw_npz" \
      --frame_dir "$frame_dir" \
      --mask_dir "$mask_dir" \
      --human_demo_root "$HUMAN_DEMO_ROOT" \
      --session "$session" \
      --camera "$camera" \
      --target_hand auto \
      --out_dir "$out_dir"
  } > "$log" 2>&1 && {
    echo "${session},${camera},ok,${log}" >> "$status_csv"
  } || {
    echo "FAILED baseline eval ${session}/${camera}; see $log" >&2
    echo "${session},${camera},failed,${log}" >> "$status_csv"
  }
done

echo "Baseline eval finished"
echo "Status: $status_csv"

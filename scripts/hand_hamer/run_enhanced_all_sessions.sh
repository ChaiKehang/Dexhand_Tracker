#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
HAMER_PY=${HAMER_PY:-/root/miniconda3/envs/hamer/bin/python}
DATA_DIR=${DATA_DIR:-${ROOT}/data/human_demo}
BASE_OUTPUT_ROOT=${BASE_OUTPUT_ROOT:-${ROOT}/outputs/hand_hamer}
ENHANCED_ROOT=${ENHANCED_ROOT:-${ROOT}/outputs/hand_hamer_enhanced}
GPU_LIST=${GPU_LIST:-0,1,2}
BATCH_SIZE=${BATCH_SIZE:-32}
FPS=${FPS:-30}
SKIP_DONE=${SKIP_DONE:-true}
SESSION_FILTER=${SESSION_FILTER:-}
LOG_DIR=${LOG_DIR:-${ROOT}/logs/hand_hamer_enhanced_all}
METRICS_DIR=${METRICS_DIR:-${ROOT}/outputs/hand_hamer_metrics}

mkdir -p "$LOG_DIR" "$ENHANCED_ROOT" "$METRICS_DIR"

echo "Enhanced batch"
echo "ROOT=$ROOT"
echo "DATA_DIR=$DATA_DIR"
echo "GPU_LIST=$GPU_LIST"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "BASE_OUTPUT_ROOT=$BASE_OUTPUT_ROOT"
echo "ENHANCED_ROOT=$ENHANCED_ROOT"
echo "SKIP_DONE=$SKIP_DONE"

status_csv="${LOG_DIR}/enhanced_status_$(date +%Y%m%d_%H%M%S).csv"
echo "session,camera,status,log" > "$status_csv"

for session_dir in "${DATA_DIR}"/*; do
  [ -d "$session_dir" ] || continue
  session=$(basename "$session_dir")
  if [ -n "$SESSION_FILTER" ] && [[ "$session" != *"$SESSION_FILTER"* ]]; then
    continue
  fi
  video_dir="${session_dir}/video"
  [ -d "$video_dir" ] || continue

  for video in "${video_dir}"/*.mkv; do
    [ -f "$video" ] || continue
    cam=$(basename "$video" .mkv)
    log="${LOG_DIR}/${session}__${cam}.log"
    mono_npz="${ENHANCED_ROOT}/${session}/traj_mono_enhanced/${cam}/mono_track_enhanced.npz"
    overlay="${ENHANCED_ROOT}/${session}/videos/${session}_${cam}_mono_enhanced_overlay.mp4"

    if [ "$SKIP_DONE" = "true" ] && [ -f "$mono_npz" ] && [ -f "$overlay" ]; then
      echo "SKIP enhanced ${session}/${cam}"
      echo "${session},${cam},skipped,${log}" >> "$status_csv"
      continue
    fi

    echo "RUN enhanced ${session}/${cam}"
    {
      echo "[$(date)] extract frames"
      bash "${ROOT}/scripts/hand_hamer/extract_frames.sh" "$session" "$cam"

      echo "[$(date)] hamer export multigpu"
      OUTPUT_ROOT="$BASE_OUTPUT_ROOT" \
      BATCH_SIZE="$BATCH_SIZE" \
      FPS="$FPS" \
      CAMERA_CALIB_DIR=none \
      bash "${ROOT}/scripts/hand_hamer/run_hamer_export_multigpu.sh" "$session" "$cam" "$GPU_LIST"

      echo "[$(date)] mono enhanced postprocess"
      "$HAMER_PY" "${ROOT}/scripts/hand_hamer/postprocess_hamer_tracks.py" \
        --raw_npz "${BASE_OUTPUT_ROOT}/${session}/traj_raw/${cam}/hamer_raw_predictions.npz" \
        --detections_jsonl "${BASE_OUTPUT_ROOT}/${session}/traj_raw/${cam}/detections.jsonl" \
        --frame_dir "${BASE_OUTPUT_ROOT}/${session}/frames/${cam}" \
        --mask_dir "${BASE_OUTPUT_ROOT}/${session}/masks/${cam}" \
        --use_hamer_default_camera \
        --session "$session" \
        --camera "$cam" \
        --target_hand auto \
        --fps "$FPS" \
        --out_dir "${ENHANCED_ROOT}/${session}/traj_mono_enhanced/${cam}" \
        --enhanced_root "$ENHANCED_ROOT"
    } > "$log" 2>&1 && {
      echo "${session},${cam},ok,${log}" >> "$status_csv"
    } || {
      echo "FAILED enhanced ${session}/${cam}; see $log" >&2
      echo "${session},${cam},failed,${log}" >> "$status_csv"
    }
  done
done

"$HAMER_PY" "${ROOT}/scripts/hand_hamer/collect_hand_metrics.py" \
  --human_demo_root "$DATA_DIR" \
  --enhanced_root "$ENHANCED_ROOT" \
  --multiview_root "${ROOT}/outputs/hand_hamer_multiview_fused" \
  --out_dir "$METRICS_DIR"

echo "Enhanced batch finished"
echo "Status: $status_csv"
echo "Metrics: ${METRICS_DIR}/hand_metrics_summary.csv"

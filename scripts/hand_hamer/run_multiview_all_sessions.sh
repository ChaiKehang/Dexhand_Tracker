#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
HAMER_PY=${HAMER_PY:-/root/miniconda3/envs/hamer/bin/python}
DATA_DIR=${DATA_DIR:-${ROOT}/data/human_demo}
ENHANCED_ROOT=${ENHANCED_ROOT:-${ROOT}/outputs/hand_hamer_enhanced}
MULTIVIEW_ROOT=${MULTIVIEW_ROOT:-${ROOT}/outputs/hand_hamer_multiview_fused}
GPU_LIST=${GPU_LIST:-3,4,5}
BATCH_SIZE=${BATCH_SIZE:-32}
FPS=${FPS:-30}
FUSION_MODE=${FUSION_MODE:-triangulated_2d}
KEYPOINT_SOURCE=${KEYPOINT_SOURCE:-hamer_proj}
WAIT_FOR_ENHANCED=${WAIT_FOR_ENHANCED:-true}
WAIT_TIMEOUT_SEC=${WAIT_TIMEOUT_SEC:-86400}
READY_ONLY=${READY_ONLY:-false}
SKIP_DONE=${SKIP_DONE:-true}
SESSION_FILTER=${SESSION_FILTER:-}
LOG_DIR=${LOG_DIR:-${ROOT}/logs/hand_hamer_multiview_all}
METRICS_DIR=${METRICS_DIR:-${ROOT}/outputs/hand_hamer_metrics}

mkdir -p "$LOG_DIR" "$MULTIVIEW_ROOT" "$METRICS_DIR"

echo "Multiview fused batch"
echo "ROOT=$ROOT"
echo "DATA_DIR=$DATA_DIR"
echo "GPU_LIST=$GPU_LIST (reserved; current multiview stage is mostly CPU/calibration geometry)"
echo "BATCH_SIZE=$BATCH_SIZE"
echo "FUSION_MODE=$FUSION_MODE"
echo "KEYPOINT_SOURCE=$KEYPOINT_SOURCE"
echo "ENHANCED_ROOT=$ENHANCED_ROOT"
echo "MULTIVIEW_ROOT=$MULTIVIEW_ROOT"
echo "WAIT_FOR_ENHANCED=$WAIT_FOR_ENHANCED"
echo "READY_ONLY=$READY_ONLY"

status_csv="${LOG_DIR}/multiview_status_$(date +%Y%m%d_%H%M%S).csv"
echo "session,status,log" > "$status_csv"

wait_for_file() {
  local path="$1"
  local start
  start=$(date +%s)
  while [ ! -f "$path" ]; do
    if [ "$WAIT_FOR_ENHANCED" != "true" ]; then
      return 1
    fi
    now=$(date +%s)
    if [ $((now - start)) -gt "$WAIT_TIMEOUT_SEC" ]; then
      return 1
    fi
    sleep 30
  done
}

for session_dir in "${DATA_DIR}"/*; do
  [ -d "$session_dir" ] || continue
  session=$(basename "$session_dir")
  if [ -n "$SESSION_FILTER" ] && [[ "$session" != *"$SESSION_FILTER"* ]]; then
    continue
  fi
  video_dir="${session_dir}/video"
  calib_dir="${session_dir}/camera_calib"
  [ -d "$video_dir" ] || continue
  [ -d "$calib_dir" ] || continue

  cams=()
  while IFS= read -r video_file; do
    cams+=("$(basename "$video_file" .mkv)")
  done < <(find "$video_dir" -maxdepth 1 -type f -name '*.mkv' | sort)
  if [ "${#cams[@]}" -lt 2 ]; then
    echo "SKIP multiview ${session}: needs at least 2 cameras" >&2
    echo "${session},skipped_too_few_cameras," >> "$status_csv"
    continue
  fi

  out_npz="${MULTIVIEW_ROOT}/${session}/traj/fused_hand_trajectory.npz"
  if [ "$SKIP_DONE" = "true" ] && [ -f "$out_npz" ]; then
    echo "SKIP multiview ${session}"
    echo "${session},skipped," >> "$status_csv"
    continue
  fi

  missing=false
  missing_paths=()
  for cam in "${cams[@]}"; do
    mono_npz="${ENHANCED_ROOT}/${session}/traj_mono_enhanced/${cam}/mono_track_enhanced.npz"
    if [ ! -f "$mono_npz" ]; then
      mono_npz="${ENHANCED_ROOT}/traj_mono_enhanced/${session}/${cam}/mono_track_enhanced.npz"
    fi
    if [ "$READY_ONLY" = "true" ] && [ ! -f "$mono_npz" ]; then
      missing=true
      missing_paths+=("$mono_npz")
      continue
    fi
    echo "Waiting for ${mono_npz}"
    if ! wait_for_file "$mono_npz"; then
      echo "MISSING enhanced npz: $mono_npz" >&2
      missing=true
      missing_paths+=("$mono_npz")
      break
    fi
  done
  if [ "$missing" = "true" ]; then
    echo "SKIP multiview ${session}: enhanced outputs not ready"
    for path in "${missing_paths[@]}"; do
      echo "  missing: $path"
    done
    echo "${session},skipped_missing_enhanced," >> "$status_csv"
    continue
  fi

  log="${LOG_DIR}/${session}.log"
  mono_root="${ENHANCED_ROOT}/${session}/traj_mono_enhanced"
  if [ ! -d "$mono_root" ]; then
    mono_root="${ENHANCED_ROOT}/traj_mono_enhanced/${session}"
  fi
  echo "RUN multiview ${session}: ${cams[*]}"
  {
    echo "[$(date)] multiview fused"
    CUDA_VISIBLE_DEVICES="$GPU_LIST" "$HAMER_PY" "${ROOT}/scripts/hand_hamer/fuse_multiview_hamer_tracks.py" \
      --session "$session" \
      --camera_names "${cams[@]}" \
      --mono_root "$mono_root" \
      --frame_root "${ROOT}/outputs/hand_hamer" \
      --calib_root "${calib_dir}" \
      --out_dir "${MULTIVIEW_ROOT}/${session}/traj" \
      --output_root "${MULTIVIEW_ROOT}/${session}" \
      --baseline_video_root "${ROOT}/outputs/hand_hamer/${session}/videos" \
      --enhanced_video_root "${ENHANCED_ROOT}/${session}/videos" \
      --fps "$FPS" \
      --fusion_mode "$FUSION_MODE" \
      --keypoint_source "$KEYPOINT_SOURCE" \
      --weight_single 0.35 \
      --weight_cross 0.20 \
      --weight_reprojection 0.35 \
      --weight_history 0.10
  } > "$log" 2>&1 && {
    echo "${session},ok,${log}" >> "$status_csv"
  } || {
    echo "FAILED multiview ${session}; see $log" >&2
    echo "${session},failed,${log}" >> "$status_csv"
  }
done

"$HAMER_PY" "${ROOT}/scripts/hand_hamer/collect_hand_metrics.py" \
  --human_demo_root "$DATA_DIR" \
  --enhanced_root "$ENHANCED_ROOT" \
  --multiview_root "$MULTIVIEW_ROOT" \
  --out_dir "$METRICS_DIR"

echo "Multiview batch finished"
echo "Status: $status_csv"
echo "Metrics: ${METRICS_DIR}/hand_metrics_summary.csv"

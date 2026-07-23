#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
THIRD_PART_ROOT=${THIRD_PART_ROOT:-/root/third_part}
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/hamer/bin/python}
CAM=${CAM:-camera_side_1}
MAX_FRAMES=${MAX_FRAMES:-50}
DEVICE=${DEVICE:-auto}

object_for_session() {
  local session="$1"
  case "$session" in
    weigh_bread*) echo "bread" ;;
    grasp_drink*|weigh_drink*) echo "bottle" ;;
    pipette_*|grasp_pipette*) echo "pipette" ;;
    *) echo "unknown" ;;
  esac
}

if [[ "$#" -gt 0 ]]; then
  sessions=("$@")
else
  mapfile -t sessions < <(find "${ROOT}/data/human_demo" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)
fi

echo "Object asset batch"
echo "ROOT=${ROOT}"
echo "THIRD_PART_ROOT=${THIRD_PART_ROOT}"
echo "CAM=${CAM}"
echo "MAX_FRAMES=${MAX_FRAMES}"
echo "DEVICE=${DEVICE}"

for session in "${sessions[@]}"; do
  object_name=$(object_for_session "$session")
  if [[ "$object_name" == "unknown" ]]; then
    echo "[SKIP] ${session}: cannot infer object name"
    continue
  fi

  video_path="${ROOT}/data/human_demo/${session}/video/${CAM}.mkv"
  pose_path="${ROOT}/data/human_demo/${session}/pose_3d.hdf5"
  calib_dir="${ROOT}/data/human_demo/${session}/camera_calib/${CAM}"
  if [[ ! -f "$video_path" ]]; then
    echo "[SKIP] ${session}: missing ${video_path}"
    continue
  fi

  echo "[RUN] ${session} -> ${object_name}"
  "${PYTHON_BIN}" "${THIRD_PART_ROOT}/build_object_asset.py" \
    --object_name "$object_name" \
    --frame_folder "$video_path" \
    --pose_3d_path "$pose_path" \
    --camera_calib_dir "$calib_dir" \
    --output_root "${THIRD_PART_ROOT}/tmp_out" \
    --asset_root "${THIRD_PART_ROOT}/tmp_assets" \
    --max_frames "$MAX_FRAMES" \
    --device "$DEVICE"
done

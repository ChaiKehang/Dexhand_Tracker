#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <object_name> <frame_folder> [device] [camera_calib_dir] [pose_3d_path]"
  echo "Example: $0 bread /root/PIteam/HO-Tracker-Baseline-Challenge/data/camera_side_1 cuda /root/PIteam/HO-Tracker-Baseline-Challenge/data/camera_calib/camera_side_1 /root/PIteam/HO-Tracker-Baseline-Challenge/data/pose_3d.hdf5"
  exit 1
fi
OBJECT_NAME=$1
FRAME_FOLDER=$2
DEVICE=${3:-auto}
CAMERA_CALIB_DIR=${4:-}
POSE_3D_PATH=${5:-}

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

# Ensure local packages are importable (editable install may be optional if already on sys.path)
python3 -m pip install --no-input -e /root/third_part/sam2 || true
# dust3r may not include install metadata; script uses local path via sys.path

# run the build script
python3 /root/third_part/build_object_asset.py \
  --object_name "$OBJECT_NAME" \
  --frame_folder "$FRAME_FOLDER" \
  --output_root /root/third_part/tmp_out \
  --asset_root /root/third_part/tmp_assets \
  --device "$DEVICE" \
  ${CAMERA_CALIB_DIR:+--camera_calib_dir "$CAMERA_CALIB_DIR"} \
  ${POSE_3D_PATH:+--pose_3d_path "$POSE_3D_PATH"} \
  --verbose

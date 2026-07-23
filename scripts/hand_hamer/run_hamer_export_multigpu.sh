#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/outputs/hand_hamer}
HAMER_ROOT=${HAMER_ROOT:-/root/PIteam/HaMeR}
HAMER_PY=${HAMER_PY:-/root/miniconda3/envs/hamer/bin/python}

SESSION=${1:?session name required, e.g. weigh_bread__left__2026_0701_0046_02}
CAM=${2:-camera_side_1}
GPU_LIST=${3:-0,1,2,3,4,5}
BATCH_SIZE=${BATCH_SIZE:-16}
BODY_DETECTOR=${BODY_DETECTOR:-regnety}
FPS=${FPS:-30}

FRAME_ROOT=${FRAME_ROOT:-${OUTPUT_ROOT}}
if [ -n "${FRAME_DIR:-}" ]; then
  FRAME_DIR=${FRAME_DIR}
elif [ -d "${FRAME_ROOT}/${SESSION}/frames/${CAM}" ]; then
  FRAME_DIR=${FRAME_ROOT}/${SESSION}/frames/${CAM}
else
  FRAME_DIR=${FRAME_ROOT}/frames/${SESSION}/${CAM}
fi
FINAL_RAW_DIR=${OUTPUT_ROOT}/${SESSION}/hamer_raw/${CAM}
FINAL_MASK_DIR=${OUTPUT_ROOT}/${SESSION}/masks/${CAM}
FINAL_TRAJ_DIR=${OUTPUT_ROOT}/${SESSION}/traj_raw/${CAM}
CAMERA_CALIB_DIR=${CAMERA_CALIB_DIR:-none}
RUN_ID=$(date +%Y%m%d_%H%M%S)
WORK_ROOT=${OUTPUT_ROOT}/${SESSION}/multigpu_work/${CAM}/${RUN_ID}

CALIB_ARGS=()
if [ -n "$CAMERA_CALIB_DIR" ] && [ "$CAMERA_CALIB_DIR" != "none" ] && [ "$CAMERA_CALIB_DIR" != "hamer_default" ]; then
  CALIB_ARGS=(--camera_calib_dir "$CAMERA_CALIB_DIR")
fi

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
NUM_GPUS=${#GPUS[@]}

if [ ! -d "$FRAME_DIR" ]; then
  echo "Frame dir not found: $FRAME_DIR" >&2
  echo "Run scripts/hand_hamer/extract_frames.sh first." >&2
  exit 1
fi

mapfile -t FRAMES < <(find "$FRAME_DIR" -maxdepth 1 -type f -name '*.jpg' | sort)
NUM_FRAMES=${#FRAMES[@]}
if [ "$NUM_FRAMES" -eq 0 ]; then
  echo "No jpg frames found in $FRAME_DIR" >&2
  exit 1
fi

echo "Session: $SESSION"
echo "Camera: $CAM"
echo "Frames: $NUM_FRAMES"
echo "GPUs: ${GPUS[*]}"
echo "Output root: $OUTPUT_ROOT"
echo "Camera calib: ${CAMERA_CALIB_DIR:-<empty>}"
if [ "${#CALIB_ARGS[@]}" -eq 0 ]; then
  echo "Projection mode: HaMeR default camera intrinsics"
else
  echo "Projection mode: HO-Tracker camera intrinsics"
fi
echo "Work dir: $WORK_ROOT"

mkdir -p "$WORK_ROOT/frames" "$WORK_ROOT/logs"
mkdir -p "$FINAL_RAW_DIR" "$FINAL_MASK_DIR" "$FINAL_TRAJ_DIR/parts"

for gpu in "${GPUS[@]}"; do
  mkdir -p "$WORK_ROOT/frames/gpu${gpu}"
done

idx=0
for frame in "${FRAMES[@]}"; do
  gpu=${GPUS[$((idx % NUM_GPUS))]}
  ln -sfn "$frame" "$WORK_ROOT/frames/gpu${gpu}/$(basename "$frame")"
  idx=$((idx + 1))
done

pids=()
for gpu in "${GPUS[@]}"; do
  PART_FRAME_DIR=$WORK_ROOT/frames/gpu${gpu}
  PART_RAW_DIR=$WORK_ROOT/hamer_raw/gpu${gpu}
  PART_MASK_DIR=$WORK_ROOT/masks/gpu${gpu}
  PART_TRAJ_DIR=$WORK_ROOT/traj_raw/gpu${gpu}
  mkdir -p "$PART_RAW_DIR" "$PART_MASK_DIR" "$PART_TRAJ_DIR"

  echo "Launching GPU $gpu on $(find "$PART_FRAME_DIR" -maxdepth 1 -type l -name '*.jpg' | wc -l) frames"
  (
    cd "$HAMER_ROOT"
    CUDA_VISIBLE_DEVICES=$gpu PYOPENGL_PLATFORM=egl "$HAMER_PY" "$ROOT/scripts/hand_hamer/run_hamer_export.py" \
      --img_folder "$PART_FRAME_DIR" \
      --out_folder "$PART_RAW_DIR" \
      --batch_size "$BATCH_SIZE" \
      --body_detector "$BODY_DETECTOR" \
      --side_view \
      --save_mesh \
      --full_frame \
      --file_type "*.jpg" \
      --session_name "$SESSION" \
      --camera_name "$CAM" \
      "${CALIB_ARGS[@]}" \
      --traj_out "$PART_TRAJ_DIR" \
      --mask_out "$PART_MASK_DIR"
  ) > "$WORK_ROOT/logs/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "All GPU workers finished. Merging outputs..."
for gpu in "${GPUS[@]}"; do
  cp -a "$WORK_ROOT/hamer_raw/gpu${gpu}/." "$FINAL_RAW_DIR/"
  cp -a "$WORK_ROOT/masks/gpu${gpu}/." "$FINAL_MASK_DIR/"
  mkdir -p "$FINAL_TRAJ_DIR/parts/gpu${gpu}"
  cp -a "$WORK_ROOT/traj_raw/gpu${gpu}/." "$FINAL_TRAJ_DIR/parts/gpu${gpu}/"
done

"$HAMER_PY" - "$FINAL_TRAJ_DIR" <<'PY'
import json
import re
import sys
from pathlib import Path

import numpy as np


def frame_order(name):
    match = re.search(r"(\d+)", str(name))
    return int(match.group(1)) if match else -1


traj_dir = Path(sys.argv[1])
part_dirs = sorted((traj_dir / "parts").glob("gpu*"))
npz_paths = [p / "hamer_raw_predictions.npz" for p in part_dirs if (p / "hamer_raw_predictions.npz").exists()]
jsonl_paths = [p / "detections.jsonl" for p in part_dirs if (p / "detections.jsonl").exists()]

if npz_paths:
    loaded = [np.load(p, allow_pickle=True) for p in npz_paths]
    keys = loaded[0].files
    merged = {}
    for key in keys:
        merged[key] = np.concatenate([d[key] for d in loaded if key in d], axis=0)
    order = np.lexsort((
        merged["person_id"] if "person_id" in merged else np.zeros(len(merged["frame_name"]), dtype=np.int32),
        np.asarray([frame_order(x) for x in merged["frame_name"]]),
    ))
    for key, value in merged.items():
        if len(value) == len(order):
            merged[key] = value[order]
    np.savez_compressed(traj_dir / "hamer_raw_predictions.npz", **merged)

if jsonl_paths:
    records = []
    for path in jsonl_paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
    records.sort(key=lambda r: (frame_order(r.get("img_fn", "")), int(r.get("person_id", 0))))
    with open(traj_dir / "detections.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Merged trajectory npz/jsonl in {traj_dir}")
PY

VIDEO_OUT=${OUTPUT_ROOT}/${SESSION}/videos/${SESSION}_${CAM}_hamer_overlay.mp4
mkdir -p "$(dirname "$VIDEO_OUT")"
ffmpeg -hide_banner -y \
  -framerate "$FPS" \
  -pattern_type glob -i "${FINAL_RAW_DIR}/frame_*_all.jpg" \
  -c:v libx264 -pix_fmt yuv420p "$VIDEO_OUT"

echo "Merged raw outputs: $FINAL_RAW_DIR"
echo "Merged masks: $FINAL_MASK_DIR"
echo "Per-GPU traj parts: $FINAL_TRAJ_DIR/parts"
echo "Video: $VIDEO_OUT"

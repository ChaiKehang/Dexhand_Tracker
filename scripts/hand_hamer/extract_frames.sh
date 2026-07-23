#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/PIteam/HO-Tracker-Baseline-Challenge
SESSION=${1:?session name required}
CAM=${2:-camera_side_1}
MAX_FRAMES=${3:-0}

VIDEO=${ROOT}/data/human_demo/${SESSION}/video/${CAM}.mkv
OUT=${ROOT}/outputs/hand_hamer/${SESSION}/frames/${CAM}

mkdir -p "$OUT"

if [ "$MAX_FRAMES" = "0" ]; then
  ffmpeg -hide_banner -y -i "$VIDEO" -vsync 0 -q:v 2 "${OUT}/frame_%06d.jpg"
else
  ffmpeg -hide_banner -y -i "$VIDEO" -frames:v "$MAX_FRAMES" -q:v 2 "${OUT}/frame_%06d.jpg"
fi

echo "frames written to $OUT"

SESSION=weigh_bread__left__2026_0701_0046_02
CAM=camera_side_1
ROOT=/root/PIteam/HO-Tracker-Baseline-Challenge
OUT_DIR=${ROOT}/outputs/hand_hamer/hamer_raw/${SESSION}/${CAM}
VIDEO_OUT=${ROOT}/outputs/hand_hamer/videos/${SESSION}_${CAM}_hamer_overlay.mp4

mkdir -p "$(dirname "$VIDEO_OUT")"

ffmpeg -hide_banner -y \
  -framerate 30 \
  -pattern_type glob -i "${OUT_DIR}/frame_*_all.jpg" \
  -c:v libx264 -pix_fmt yuv420p "$VIDEO_OUT"
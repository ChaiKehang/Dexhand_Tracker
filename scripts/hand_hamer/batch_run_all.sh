#!/usr/bin/env bash
# =============================================================================
# batch_run_all.sh — 批量对所有 human_demo 序列执行 抽帧 → 推理 → 视频生成
# =============================================================================
# 用法:
#   bash scripts/hand_hamer/batch_run_all.sh                        # 全部
#   bash scripts/hand_hamer/batch_run_all.sh 0,1,2,3               # 指定 GPU
#   bash scripts/hand_hamer/batch_run_all.sh 0,1,2,3,4,5 --dry-run  # 预览
#   bash scripts/hand_hamer/batch_run_all.sh 0,1,2,3,4,5 --skip-done # 跳过已完成
# =============================================================================
set -euo pipefail

ROOT=${ROOT:-/root/PIteam/HO-Tracker-Baseline-Challenge}
GPU_LIST=${1:-0,1,2,3,4,5}
SKIP_DONE=true    # 默认跳过已有输出的序列
DRY_RUN=false

# 解析额外参数
for arg in "${@:2}"; do
  case "$arg" in
    --dry-run) DRY_RUN=true ;;
    --no-skip) SKIP_DONE=false ;;
    --skip-done) SKIP_DONE=true ;;
  esac
done

DATA_DIR="${ROOT}/data/human_demo"
LOG_DIR="${ROOT}/logs/batch_hamer"
SUMMARY_LOG="${LOG_DIR}/batch_summary_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

# 颜色输出
red()    { echo -e "\033[31m$*\033[0m"; }
green()  { echo -e "\033[32m$*\033[0m"; }
yellow() { echo -e "\033[33m$*\033[0m"; }
bold()   { echo -e "\033[1m$*\033[0m"; }

# ─── 统计变量 ───
TOTAL=0; SUCCESS=0; SKIPPED=0; FAILED=0
declare -a FAILED_LIST=()

log_summary() {
  local msg="$1"
  echo "$(date '+%H:%M:%S')  $msg" | tee -a "$SUMMARY_LOG"
}

bold "=============================================="
bold "  HaMeR Batch Pipeline — $(date '+%Y-%m-%d %H:%M:%S')"
bold "  Data dir : $DATA_DIR"
bold "  GPU list : $GPU_LIST"
bold "  Skip done: $SKIP_DONE"
bold "  Dry run  : $DRY_RUN"
bold "=============================================="
echo ""

# ─── 遍历所有序列 ───
for SESSION_DIR in "$DATA_DIR"/*/; do
  SESSION=$(basename "$SESSION_DIR")
  # 跳过非序列目录
  [[ "$SESSION" == "README.md" ]] && continue

  VIDEO_DIR="${SESSION_DIR}/video"
  [ ! -d "$VIDEO_DIR" ] && { yellow "  ⚠ $SESSION: 无 video 目录，跳过"; continue; }

  # ─── 遍历该序列下的所有相机 ───
  for VIDEO_FILE in "$VIDEO_DIR"/*.mkv; do
    [ ! -f "$VIDEO_FILE" ] && continue
    CAM=$(basename "$VIDEO_FILE" .mkv)
    TOTAL=$((TOTAL + 1))

    FRAME_DIR="${ROOT}/outputs/hand_hamer/frames/${SESSION}/${CAM}"
    VIDEO_OUT="${ROOT}/outputs/hand_hamer/videos/${SESSION}_${CAM}_hamer_overlay.mp4"

    # ─── 检查是否已完成 ───
    if [ "$SKIP_DONE" = true ] && [ -f "$VIDEO_OUT" ]; then
      green "  ✅ [$SESSION / $CAM] 已完成，跳过"
      SKIPPED=$((SKIPPED + 1))
      continue
    fi

    echo ""
    bold "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    bold "  [$TOTAL] $SESSION / $CAM"
    bold "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    if [ "$DRY_RUN" = true ]; then
      yellow "  [DRY-RUN] 将执行:"
      echo "    1. extract_frames:  $VIDEO_FILE → $FRAME_DIR"
      echo "    2. hamer_export:    $SESSION $CAM $GPU_LIST"
      echo "    3. video:          $VIDEO_OUT"
      continue
    fi

    RUN_LOG="${LOG_DIR}/${SESSION}__${CAM}.log"
    START_TIME=$(date +%s)

    # ─── Step 1: 抽帧 ───
    log_summary "[$SESSION / $CAM] Step 1/3: 抽帧..."
    if bash "${ROOT}/scripts/hand_hamer/extract_frames.sh" "$SESSION" "$CAM" >> "$RUN_LOG" 2>&1; then
      log_summary "  抽帧完成 ($(find "$FRAME_DIR" -name '*.jpg' | wc -l) frames)"
    else
      red "  ❌ 抽帧失败！查看日志: $RUN_LOG"
      FAILED=$((FAILED + 1))
      FAILED_LIST+=("${SESSION}/${CAM} [extract_frames]")
      continue
    fi

    # ─── Step 2: HaMeR 多 GPU 推理 + 视频生成 ───
    log_summary "[$SESSION / $CAM] Step 2/3: HaMeR 推理 (GPUs: $GPU_LIST)..."
    if bash "${ROOT}/scripts/hand_hamer/run_hamer_export_multigpu.sh" \
         "$SESSION" "$CAM" "$GPU_LIST" >> "$RUN_LOG" 2>&1; then
      ELAPSED=$(( $(date +%s) - START_TIME ))
      log_summary "  HaMeR 完成 (耗时 ${ELAPSED}s)"
    else
      red "  ❌ HaMeR 推理失败！查看日志: $RUN_LOG"
      FAILED=$((FAILED + 1))
      FAILED_LIST+=("${SESSION}/${CAM} [hamer_export]")
      continue
    fi

    # ─── 验证输出 ───
    if [ -f "$VIDEO_OUT" ]; then
      green "  ✅ 完成！视频: $VIDEO_OUT"
      SUCCESS=$((SUCCESS + 1))
    else
      yellow "  ⚠ 推理完成但未找到视频文件: $VIDEO_OUT"
      SUCCESS=$((SUCCESS + 1))  # 算部分成功
    fi

  done
done

# ─── 最终汇总 ───
echo ""
bold "=============================================="
bold "  Batch 完成汇总"
bold "=============================================="
echo "  总计 : $TOTAL"
echo "  成功 : $SUCCESS  $(green '✔')"
echo "  跳过 : $SKIPPED  (已有输出)"
echo "  失败 : $FAILED   $(red '✘')"
echo ""
echo "  日志目录: $LOG_DIR"
echo "  汇总日志: $SUMMARY_LOG"

if [ ${#FAILED_LIST[@]} -gt 0 ]; then
  echo ""
  red "  失败列表:"
  for item in "${FAILED_LIST[@]}"; do
    red "    - $item"
  done
fi

echo ""
green "所有成功输出的视频:"
find "${ROOT}/outputs/hand_hamer/videos/" -name "*_hamer_overlay.mp4" -type f 2>/dev/null | sort | while read -r v; do
  echo "  $(ls -lh "$v" | awk '{print $5}')  $v"
done

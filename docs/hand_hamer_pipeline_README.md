# HaMeR 手部重建增强流水线手册

本文档说明如何在 `HO-Tracker-Baseline-Challenge` 中跑通 HaMeR 手部重建增强项目：从视频抽帧、HaMeR raw baseline、多 GPU 推理、单视角时序增强、多视角融合、指标汇总，到转换为 HO-Tracker 可读取的 pkl 文件。

适用路径：

```text
项目根目录: /root/PIteam/HO-Tracker-Baseline-Challenge
HaMeR 仓库: /root/PIteam/HaMeR
数据目录: /root/PIteam/HO-Tracker-Baseline-Challenge/data/human_demo
```

## 1. 项目目标与三套输出

本项目围绕赛题手部重建部分，产出 2D 遮罩、3D 手部表示、连续轨迹、可视化视频、失败分析和 HO-Tracker pkl。

三套方法：

```text
baseline:
  HaMeR 逐帧 raw 输出。
  产出 raw MANO / mesh / joints / projected MASK / overlay。

enhanced:
  在单视角 HaMeR raw 结果上做目标手选择、时序关联、插值、平滑和质量分析。
  产出 mono_track_enhanced.npz、质量报告、增强 overlay、MASK overlay。

multiview:
  基于三视角 enhanced 轨迹、2D keypoints、相机内外参做多视角融合。
  产出 fused_hand_trajectory.npz、view_quality.csv、三视角重投影视频。
```

当前实现边界：

```text
1. multiview 不重新分割 2D mask。
   outputs/hand_hamer_multiview_fused/<session>/masks/
   是从单视角 HaMeR projected MANO mask 复制来的参考 mask。

2. multiview pkl 不是完整 multiview MANO refit。
   它使用 fused joints / trajectory 作为 multiview 轨迹，
   MANO pose / betas 来自 reference enhanced mono track。

3. multiview pkl 依赖 fused_hand_trajectory.npz。
   如果某个 session 没有：
   outputs/hand_hamer_multiview_fused/<session>/traj/fused_hand_trajectory.npz
   就不会生成 hamer_multiview_<session>@0。

4. 当前推荐输出是 session-first。
   runner 已优先使用 session-first，并保留旧路径 fallback。
   如果你看到旧顶层目录，通常是历史输出或手动命令造成的，需要按第 6.6 节检查。
```

## 2. 目录约定

输入：

```text
data/human_demo/<session>/
  pose_3d.hdf5
  video/
    camera_side_1.mkv
    camera_side_2.mkv
    camera_top.mkv
  camera_calib/
    camera_side_1/cam_intr.pkl
    camera_side_1/cam_extr.pkl
    camera_side_2/cam_intr.pkl
    camera_side_2/cam_extr.pkl
    camera_top/cam_intr.pkl
    camera_top/cam_extr.pkl
```

主要输出：

```text
outputs/hand_hamer/
  <session>/
    frames/<camera>/frame_*.jpg
    hamer_raw/<camera>/frame_*_all.jpg
    hamer_raw/<camera>/frame_*_0.obj
    masks/<camera>/frame_*_left_0.png
    masks/<camera>/frame_*_right_0.png
    traj_raw/<camera>/detections.jsonl
    traj_raw/<camera>/hamer_raw_predictions.npz
    videos/<session>_<camera>_hamer_overlay.mp4

outputs/hand_hamer_enhanced/
  <session>/
    masks/<camera>/frame_*.png
    report_frames/<camera>/
    traj_mono_enhanced/<camera>/mono_track_enhanced.npz
    traj_mono_enhanced/<camera>/mono_quality_summary.json
    videos/<session>_<camera>_mono_enhanced_overlay.mp4
    videos/<session>_<camera>_mask_overlay.mp4

outputs/hand_hamer_multiview_fused/
  <session>/
    traj/fused_hand_trajectory.npz
    traj/view_quality.csv
    traj/multiview_fused_summary.json
    videos/
    report_frames/<camera>/
    masks/<camera>/frame_*.png
    single_view_reference_videos/*_mask_overlay.mp4

data/HO-Tracker/data/test_sample/
  h1o1/hamer_<method>_<session>@0/
  h2o2/hamer_<method>_<session>@0/
```

路径模式说明：

```text
推荐结构，也就是本文后续命令默认使用：
outputs/hand_hamer/<session>/frames/<camera>
outputs/hand_hamer/<session>/traj_raw/<camera>
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>

历史旧结构，部分早期输出可能还残留：
outputs/hand_hamer/frames/<session>/<camera>
outputs/hand_hamer/traj_raw/<session>/<camera>
outputs/hand_hamer_enhanced/traj_mono_enhanced/<session>/<camera>
```

当前脚本已尽量兼容两种结构。新增输出优先写 session-first。

## 3. 环境安装

### 3.1 创建 conda 环境

HaMeR 建议单独环境，不要和 IsaacGym 环境混用。

```bash
conda create -y -n hamer python=3.10
conda activate hamer
python -m pip install -U pip setuptools wheel
```

### 3.2 安装 PyTorch

4090 当前可用组合：

```bash
conda activate hamer
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
```

如果驱动或 CUDA 组合变化，先检查：

```bash
nvidia-smi
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY
```

### 3.3 安装 HaMeR 和 ViTPose

```bash
cd /root/PIteam
git clone --recursive https://github.com/geopavlakos/hamer.git HaMeR
cd /root/PIteam/HaMeR
git submodule update --init --recursive

conda activate hamer
pip install -e ".[all]"
pip install -v -e third-party/ViTPose
```

安装常用依赖：

```bash
pip install h5py pandas opencv-python imageio imageio-ffmpeg scipy scikit-image
```

确认 ffmpeg：

```bash
ffmpeg -version | head
```

### 3.4 下载权重与 MANO

HaMeR demo 权重：

```bash
cd /root/PIteam/HaMeR
conda activate hamer
bash fetch_demo_data.sh
```

MANO 模型需按官网许可下载 `MANO_RIGHT.pkl`，放到：

```bash
mkdir -p /root/PIteam/HaMeR/_DATA/data/mano
ls -lh /root/PIteam/HaMeR/_DATA/data/mano/MANO_RIGHT.pkl
```

### 3.5 官方 demo smoke test

```bash
cd /root/PIteam/HaMeR
conda activate hamer

python demo.py \
  --img_folder example_data \
  --out_folder /root/PIteam/HO-Tracker-Baseline-Challenge/outputs/hand_hamer/demo_out \
  --batch_size 16 \
  --side_view \
  --save_mesh \
  --full_frame
```

预期看到图片、`.obj` mesh 和 overlay。

## 4. 单任务运行

先进入项目根目录：

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate hamer

SESSION=weigh_bread__left__2026_0701_0046_02
CAM=camera_side_1
```

### 4.1 抽帧

```bash
bash scripts/hand_hamer/extract_frames.sh "$SESSION" "$CAM" 0
```

输出：

```text
outputs/hand_hamer/<session>/frames/<camera>/frame_000001.jpg
```

只抽前 120 帧：

```bash
bash scripts/hand_hamer/extract_frames.sh "$SESSION" "$CAM" 120
```

### 4.2 多 GPU HaMeR raw export

```bash
GPU_LIST=0,1,2 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_hamer_export_multigpu.sh "$SESSION" "$CAM" "$GPU_LIST"
```

输出：

```text
outputs/hand_hamer/<session>/hamer_raw/<camera>/frame_*_all.jpg
outputs/hand_hamer/<session>/masks/<camera>/frame_*.png
outputs/hand_hamer/<session>/traj_raw/<camera>/detections.jsonl
outputs/hand_hamer/<session>/traj_raw/<camera>/hamer_raw_predictions.npz
outputs/hand_hamer/<session>/videos/<session>_<camera>_hamer_overlay.mp4
```

说明：

```text
run_hamer_export_multigpu.sh 会把帧按轮询方式分到多个 GPU。
每个 GPU 先写 parts/gpu*/，最后合并成一个 hamer_raw_predictions.npz。
默认使用 HaMeR default camera projection，不使用 HO-Tracker 相机参数。
```

### 4.3 单视角 enhanced postprocess

如果只跑一个任务，可以直接调用后处理：

```bash
python scripts/hand_hamer/postprocess_hamer_tracks.py \
  --raw_npz outputs/hand_hamer/${SESSION}/traj_raw/${CAM}/hamer_raw_predictions.npz \
  --detections_jsonl outputs/hand_hamer/${SESSION}/traj_raw/${CAM}/detections.jsonl \
  --frame_dir outputs/hand_hamer/${SESSION}/frames/${CAM} \
  --mask_dir outputs/hand_hamer/${SESSION}/masks/${CAM} \
  --use_hamer_default_camera \
  --session "$SESSION" \
  --camera "$CAM" \
  --target_hand auto \
  --fps 30 \
  --out_dir outputs/hand_hamer_enhanced/${SESSION}/traj_mono_enhanced/${CAM} \
  --enhanced_root outputs/hand_hamer_enhanced
```

输出：

```text
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>/mono_track_enhanced.npz
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>/mono_quality_summary.json
outputs/hand_hamer_enhanced/<session>/videos/<session>_<camera>_mono_enhanced_overlay.mp4
outputs/hand_hamer_enhanced/<session>/videos/<session>_<camera>_mask_overlay.mp4
```

### 4.4 多视角 fused

多视角需要同一 session 的多个 camera 都已有 `mono_track_enhanced.npz`。

```bash
python scripts/hand_hamer/fuse_multiview_hamer_tracks.py \
  --session "$SESSION" \
  --camera_names camera_side_1 camera_side_2 camera_top \
  --mono_root outputs/hand_hamer_enhanced/${SESSION}/traj_mono_enhanced \
  --frame_root outputs/hand_hamer \
  --calib_root data/human_demo/${SESSION}/camera_calib \
  --out_dir outputs/hand_hamer_multiview_fused/${SESSION}/traj \
  --output_root outputs/hand_hamer_multiview_fused/${SESSION} \
  --baseline_video_root outputs/hand_hamer/${SESSION}/videos \
  --enhanced_video_root outputs/hand_hamer_enhanced/${SESSION}/videos \
  --fps 30 \
  --fusion_mode triangulated_2d \
  --keypoint_source hamer_proj \
  --weight_single 0.35 \
  --weight_cross 0.20 \
  --weight_reprojection 0.35 \
  --weight_history 0.10
```

输出：

```text
outputs/hand_hamer_multiview_fused/<session>/traj/fused_hand_trajectory.npz
outputs/hand_hamer_multiview_fused/<session>/traj/view_quality.csv
outputs/hand_hamer_multiview_fused/<session>/traj/multiview_fused_summary.json
outputs/hand_hamer_multiview_fused/<session>/videos/
outputs/hand_hamer_multiview_fused/<session>/report_frames/
```

### 4.5 单任务转换为 HO-Tracker pkl

baseline：

```bash
python scripts/hand_hamer/export_hamer_to_hotracker_sample.py \
  --source-kind baseline \
  --session "$SESSION" \
  --camera "$CAM" \
  --side left \
  --data-type h1o1 \
  --sample-id hamer_baseline_${SESSION}@0
```

enhanced：

```bash
python scripts/hand_hamer/export_hamer_to_hotracker_sample.py \
  --source-kind enhanced \
  --session "$SESSION" \
  --camera "$CAM" \
  --side left \
  --data-type h1o1 \
  --sample-id hamer_enhanced_${SESSION}@0
```

multiview：

```bash
python scripts/hand_hamer/export_hamer_to_hotracker_sample.py \
  --source-kind multiview \
  --session "$SESSION" \
  --camera "$CAM" \
  --reference-camera "$CAM" \
  --side left \
  --data-type h1o1 \
  --sample-id hamer_multiview_${SESSION}@0
```

输出：

```text
data/HO-Tracker/data/test_sample/h1o1/hamer_baseline_<session>@0/
  left_hand.pkl
  left_obj.pkl
  left_urdf/
```

右手任务把 `--side left` 改成 `--side right`。双手任务使用 `--data-type h2o2`。

## 5. 全量运行

### 5.1 enhanced 全量

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate hamer

GPU_LIST=0,1,2 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_enhanced_all_sessions.sh
```

只跑名字包含某字符串的 session：

```bash
SESSION_FILTER=weigh_bread \
GPU_LIST=0,1,2 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_enhanced_all_sessions.sh
```

强制重跑：

```bash
SKIP_DONE=false \
GPU_LIST=0,1,2 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_enhanced_all_sessions.sh
```

日志：

```text
logs/hand_hamer_enhanced_all/
```

### 5.2 multiview 全量

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate hamer

GPU_LIST=3,4,5 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_multiview_all_sessions.sh
```

说明：

```text
multiview 阶段主要是 NumPy/OpenCV/相机几何，GPU 占用很低。
GPU_LIST=3,4,5 的目的主要是和 enhanced 全量脚本区分资源。
WAIT_FOR_ENHANCED=true 时，multiview 会等待 enhanced 输出存在。
```

两个终端并行跑：

```bash
# 终端 1
GPU_LIST=0,1,2 BATCH_SIZE=32 bash scripts/hand_hamer/run_enhanced_all_sessions.sh

# 终端 2
GPU_LIST=3,4,5 BATCH_SIZE=32 bash scripts/hand_hamer/run_multiview_all_sessions.sh
```

如果只想处理已经就绪的 enhanced，不等待：

```bash
READY_ONLY=true \
WAIT_FOR_ENHANCED=false \
GPU_LIST=3,4,5 \
BATCH_SIZE=32 \
bash scripts/hand_hamer/run_multiview_all_sessions.sh
```

### 5.3 baseline eval 全量

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate hamer

bash scripts/hand_hamer/run_baseline_eval_all_sessions.sh
```

输出：

```text
outputs/hand_hamer_baseline_eval/<session>/<camera>/baseline_quality_summary.json
outputs/hand_hamer_baseline_eval/<session>/<camera>/baseline_quality_summary.csv
outputs/hand_hamer_baseline_eval/<session>/<camera>/baseline_frame_quality.csv
outputs/hand_hamer_baseline_eval/<session>/<camera>/baseline_failure_frames.json
```

### 5.4 指标汇总

```bash
python scripts/hand_hamer/collect_hand_metrics.py \
  --human_demo_root data/human_demo \
  --enhanced_root outputs/hand_hamer_enhanced \
  --baseline_eval_root outputs/hand_hamer_baseline_eval \
  --multiview_root outputs/hand_hamer_multiview_fused \
  --out_dir outputs/hand_hamer_metrics
```

输出：

```text
outputs/hand_hamer_metrics/hand_metrics_summary.csv
outputs/hand_hamer_metrics/hand_metrics_summary.json
```

### 5.5 pkl 全量导出

当前已经用完整任务名批量导出过一次，状态表在：

```text
outputs/hand_hamer_hotracker_exports_status.csv
```

如果需要重新导出，按以下策略：

```text
lh session -> h1o1，生成 left_hand.pkl / left_obj.pkl / left_urdf
rh session -> h1o1，生成 right_hand.pkl / right_obj.pkl / right_urdf
bih session -> h2o2，baseline 可生成 left+right；enhanced/multiview 当前通常只有主手轨迹
```

单任务命令见第 4.5 节。批量导出建议复用已验证的 `export_hamer_to_hotracker_sample.py`，逐 session 调用 `--source-kind baseline/enhanced/multiview`。

已导出样例命名：

```text
data/HO-Tracker/data/test_sample/h1o1/hamer_baseline_weigh_bread__left__2026_0701_0046_02@0/
data/HO-Tracker/data/test_sample/h1o1/hamer_enhanced_weigh_bread__left__2026_0701_0046_02@0/
data/HO-Tracker/data/test_sample/h1o1/hamer_multiview_weigh_bread__left__2026_0701_0046_02@0/
```



## 6. 常见问题

### 6.1 MANO 文件缺失

症状：

```text
MANO_RIGHT.pkl not found
```

处理：

```bash
ls -lh /root/PIteam/HaMeR/_DATA/data/mano/MANO_RIGHT.pkl
```

### 6.2 CUDA / PyTorch 不兼容

症状：

```text
The NVIDIA driver on your system is too old
```

处理：

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

根据 driver 支持的 CUDA 版本安装对应 torch wheel。

### 6.3 视频在 VS Code 里打不开

VS Code 内置播放器更稳定支持 H.264。生成视频时使用：

```bash
ffmpeg -hide_banner -y \
  -framerate 30 \
  -pattern_type glob -i "frame_*_all.jpg" \
  -c:v libx264 -pix_fmt yuv420p out.mp4
```

### 6.4 multiview 等待不结束

原因通常是 enhanced 某个 camera 没有生成：

```text
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>/mono_track_enhanced.npz
```

当前推荐路径是：

```text
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>/mono_track_enhanced.npz
```

检查：

```bash
find outputs/hand_hamer_enhanced -name mono_track_enhanced.npz | sort
```

只处理已就绪数据：

```bash
READY_ONLY=true WAIT_FOR_ENHANCED=false bash scripts/hand_hamer/run_multiview_all_sessions.sh
```

### 6.5 缺少 multiview pkl

multiview pkl 需要：

```text
outputs/hand_hamer_multiview_fused/<session>/traj/fused_hand_trajectory.npz
```

没有这个文件时，不生成 multiview pkl。先跑 multiview，再导出 pkl。

注意：multiview pkl 当前不是完整 multiview MANO refit。

```text
fused joints / trajectory: 来自 fused_hand_trajectory.npz
MANO pose / betas: 来自 --reference-camera 对应的 enhanced mono_track_enhanced.npz
用途: 给 HO-Tracker 一个可读 hand.pkl，并保留 multiview 轨迹信息
限制: 不代表已经对 MANO pose 做了三视角联合优化
```

### 6.6 路径整理后的注意事项

当前推荐展示目录是 session-first：

```text
outputs/hand_hamer/<session>/frames/<camera>
outputs/hand_hamer/<session>/traj_raw/<camera>
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>
```

历史旧路径可能存在：

```text
outputs/hand_hamer/frames/<session>/<camera>
outputs/hand_hamer/traj_raw/<session>/<camera>
outputs/hand_hamer_enhanced/traj_mono_enhanced/<session>/<camera>
```

当前 runner 已优先使用 session-first，并对旧路径做 fallback。
如果重跑后看到旧顶层目录，通常是历史文件或手动命令造成的。

检查是否有旧顶层目录：

```bash
find outputs/hand_hamer/frames outputs/hand_hamer/traj_raw outputs/hand_hamer_enhanced/traj_mono_enhanced \
  -maxdepth 3 -type f 2>/dev/null | head
```

如果上面有输出，先确认是否是旧结果；不要直接删除。需要整理时，把文件归并到：

```text
outputs/hand_hamer/<session>/frames/<camera>
outputs/hand_hamer/<session>/traj_raw/<camera>
outputs/hand_hamer_enhanced/<session>/traj_mono_enhanced/<camera>
```

如果只是重新跑，优先使用本文第 4 节和第 5 节的命令。

## 7. 快速检查命令

检查三套输出是否存在：

```bash
SESSION=weigh_bread__left__2026_0701_0046_02
CAM=camera_side_1

ls outputs/hand_hamer/${SESSION}/traj_raw/${CAM}/hamer_raw_predictions.npz
ls outputs/hand_hamer_enhanced/${SESSION}/traj_mono_enhanced/${CAM}/mono_track_enhanced.npz
ls outputs/hand_hamer_multiview_fused/${SESSION}/traj/fused_hand_trajectory.npz
```

检查 HO-Tracker pkl：

```bash
find data/HO-Tracker/data/test_sample -maxdepth 3 -type f -name '*_hand.pkl' | sort
```

检查指标：

```bash
ls -lh outputs/hand_hamer_metrics/hand_metrics_summary.csv
```

检查视频编码：

```bash
ffprobe -hide_banner outputs/hand_hamer_enhanced/${SESSION}/videos/${SESSION}_${CAM}_mono_enhanced_overlay.mp4
```

# SHARPA-hand_hamer-OBJECT_ASSET-integrated 技术栈整合文档

本文档将 `docs/` 下四份说明文档按技术栈顺序整合为单一文档，顺序为 `SHARPA -> hand_hamer -> OBJECT_ASSET -> integrated`。

原始来源文档：
- `SHARPA_TRACKING.md`：Sharpa 灵巧手追踪
- `hand_hamer_pipeline_README.md`：Hand-HaMeR 手部重建流水线
- `OBJECT_ASSET_RECONSTRUCTION.md`：物体形状重建与 IsaacGym Asset
- `integrated_pipeline_README.md`：集成流水线

## 目录
1. SHARPA：Sharpa 灵巧手追踪
2. hand_hamer：Hand-HaMeR 手部重建流水线
3. OBJECT_ASSET：物体形状重建与 IsaacGym Asset
4. integrated：集成流水线

## 第 1 部分：SHARPA - Sharpa 灵巧手追踪

来源：`SHARPA_TRACKING.md`

### Sharpa Tracking 可复现性说明

本文档记录当前 Sharpa 灵巧手追踪集成方案、运行命令、checkpoint、rollout 输出和已知限制，用于 3.1 Sharpa Tracking 提交。

#### 1. 范围

目标是在现有 HO-Tracker / ManipTrans / IsaacGym 代码库中，运行面向 Sharpa 灵巧手的 Hand-Object Tracking 策略。

本次提交采用逐序列一对一协议：

| 序列 | Baseline 训练 | Baseline 测试 | Improved 训练 | Improved 测试 |
|---|---|---|---|---|
| `0f900@0` | 同一序列 | 同一序列 | 同一序列 | 同一序列 |
| `1c03f@17` | 同一序列 | 同一序列 | 同一序列 | 同一序列 |
| `2ddc8@2` | 同一序列 | 同一序列 | 同一序列 | 同一序列 |
| `380a3@2` | 同一序列 | 同一序列 | 同一序列 | 同一序列 |
| `d6fe3@0` | 同一序列 | 同一序列 | 同一序列 | 同一序列 |

该协议用于验证 Sharpa 追踪流水线、checkpoint 保存、rollout 生成、评分和可视化。它不是 held-out 泛化实验。

Sharpa 来源：<https://github.com/sharpa-robotics/sharpa-manus-sdk>

#### 2. 代码与 Asset 改动

##### Sharpa URDF / Mesh Asset

Sharpa asset 放置在：

```text
maniptrans_envs/assets/sharpa_wave/
```

主要文件：

```text
maniptrans_envs/assets/sharpa_wave/left_sharpa_wave/left_sharpa_wave.urdf
maniptrans_envs/assets/sharpa_wave/right_sharpa_wave/right_sharpa_wave.urdf
maniptrans_envs/assets/sharpa_wave/left_sharpa_wave/meshes/
maniptrans_envs/assets/sharpa_wave/right_sharpa_wave/meshes/
```

##### Dexhand 接口

Sharpa dexhand 接口：

```text
maniptrans_envs/lib/envs/dexhands/sharpa.py
```

该文件定义：

- Sharpa body/link 名称。
- Sharpa DOF 名称和 qpos 顺序。
- 用于重定向的 `hand2dex_mapping` / `dex2hand_mapping`。
- 指尖和接触 link 名称。
- 通过 `@register_dexhand("sharpa_lh")` 和 `@register_dexhand("sharpa_rh")` 注册左右手。

##### Task / Env

追踪环境使用现有 ResDexHand task：

```text
maniptrans_envs/lib/envs/tasks/dexhandmanip_sh.py
main/cfg/task/ResDexHand.yaml
```

动作维度根据 dexhand DOF 数计算：

```text
numActions = 6 + dexhand.n_dofs
```

对 Sharpa LH 来说，观测到的 DOF 数是 22，因此策略动作维度是 28。

现有 observation 已经包含 target-current 追踪误差，包括：

- wrist position / rotation / velocity deltas
- joint position / velocity deltas
- object position / rotation / velocity deltas
- object-to-joint distances
- fingertip distance target features

##### Improved 方法

Improved 方法保留原始 PPO runner 和原始追踪 reward，然后增加一个由配置开关控制的 reward shaping 项：

```yaml
task.env.improvedReward.enabled=true
task.env.improvedReward.actionPenalty=0.002
task.env.improvedReward.actionDeltaPenalty=0.004
```

Improved 同时使用更强的动作平滑：

```text
actionsMovingAverage=0.2
```

Baseline 保持：

```text
actionsMovingAverage=0.4
task.env.improvedReward.enabled=false
```

注意：`improvedReward.enabled` 默认是 `false`，因此 baseline 命令路径不会使用新增的 improved reward 分支。

#### 3. 重定向目标

Sharpa 重定向目标位于：

```text
data/retargeting/HO-Tracker/mano2sharpa_lh/test_sample/h1o1/0f900@0/opt.pkl
data/retargeting/HO-Tracker/mano2sharpa_lh/test_sample/h2o2/1c03f@17/opt.pkl
data/retargeting/HO-Tracker/mano2sharpa_lh/test_sample/h1o1/2ddc8@2/opt.pkl
data/retargeting/HO-Tracker/mano2sharpa_lh/test_sample/h2o2/380a3@2/opt.pkl
data/retargeting/HO-Tracker/mano2sharpa_lh/test_sample/h2o2/d6fe3@0/opt.pkl
```

Sharpa 使用过的重定向命令示例：

```bash
python main/dataset/mano2dexhand.py \
  --data_idx 0f900@0 \
  --side left \
  --dexhand sharpa \
  --headless \
  --iter 7000
```

#### 4. 训练命令

##### Baseline：Sharpa PPO 逐序列训练

Baseline 使用原始 PPO 逻辑、原始追踪 reward 和原始训练路径。

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

while read IDX; do
  python main/rl/train.py task=ResDexHand dexhand=sharpa side=LH headless=true \
    num_envs=4096 learning_rate=2e-4 test=false randomStateInit=true \
    dataIndices=[$IDX] actionsMovingAverage=0.4 \
    experiment=sharpa_perseq max_iterations=100
done < sharpa_perseq_ids.txt
```

##### Improved：Sharpa PPO 逐序列训练

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

while read IDX; do
  python main/rl/train.py task=ResDexHand dexhand=sharpa side=LH headless=true \
    num_envs=4096 learning_rate=2e-4 test=false randomStateInit=true \
    dataIndices=[$IDX] actionsMovingAverage=0.2 \
    experiment=sharpa_improved_1to1 max_iterations=200 \
    task.env.improvedReward.enabled=true \
    task.env.improvedReward.actionPenalty=0.002 \
    task.env.improvedReward.actionDeltaPenalty=0.004
done < sharpa_perseq_ids.txt
```

单序列 improved 命令示例：

```bash
python main/rl/train.py task=ResDexHand dexhand=sharpa side=LH headless=true \
  num_envs=4096 learning_rate=2e-4 test=false randomStateInit=true \
  dataIndices=[0f900@0] actionsMovingAverage=0.2 \
  experiment=sharpa_improved_1to1 max_iterations=200 \
  task.env.improvedReward.enabled=true \
  task.env.improvedReward.actionPenalty=0.002 \
  task.env.improvedReward.actionDeltaPenalty=0.004
```

#### 5. Checkpoints

Checkpoint 存储在 `runs/` 下，并使用项目要求的命名结构：

```text
runs/{tag}_{seq_id}_sharpa_lh__{timestamp}/nn/last_{tag}_ep_{epoch}_rew_{reward}_sr_{success_rate}_fr_{failure_rate}.pth
```

##### Baseline Checkpoints

```text
runs/sharpa_perseq_0f900@0_sharpa_lh__07-05-10-18-07/nn/last_sharpa_perseq_ep_100_rew_945.76227_sr_0.2819317579269409_fr_0.7180680632591248.pth
runs/sharpa_perseq_1c03f@17_sharpa_lh__07-05-10-27-58/nn/last_sharpa_perseq_ep_100_rew_883.52234_sr_0.499337762594223_fr_0.5006622076034546.pth
runs/sharpa_perseq_2ddc8@2_sharpa_lh__07-05-10-36-58/nn/last_sharpa_perseq_ep_100_rew_252.39658_sr_0.2800396978855133_fr_0.7199603319168091.pth
runs/sharpa_perseq_380a3@2_sharpa_lh__07-05-10-46-22/nn/last_sharpa_perseq_ep_100_rew_2154.2793_sr_0.8340179324150085_fr_0.16598184406757355.pth
runs/sharpa_perseq_d6fe3@0_sharpa_lh__07-05-10-55-07/nn/last_sharpa_perseq_ep_100_rew_818.0928_sr_0.7191267013549805_fr_0.2808731496334076.pth
```

##### Improved Checkpoints

```text
runs/sharpa_improved_1to1_0f900@0_sharpa_lh__07-05-11-40-10/nn/last_sharpa_improved_1to1_ep_200_rew_596.20496_sr_0.26961418986320496_fr_0.7303857207298279.pth
runs/sharpa_improved_1to1_1c03f@17_sharpa_lh__07-05-11-40-18/nn/last_sharpa_improved_1to1_ep_200_rew_579.9747_sr_0.3150531053543091_fr_0.6849468946456909.pth
runs/sharpa_improved_1to1_2ddc8@2_sharpa_lh__07-05-12-01-27/nn/last_sharpa_improved_1to1_ep_200_rew_16.495352_sr_0.006578946951776743_fr_0.9934210777282715.pth
runs/sharpa_improved_1to1_380a3@2_sharpa_lh__07-05-12-01-27/nn/last_sharpa_improved_1to1_ep_200_rew_2377.7427_sr_0.8480010628700256_fr_0.15199874341487885.pth
runs/sharpa_improved_1to1_d6fe3@0_sharpa_lh__07-05-12-01-30/nn/last_sharpa_improved_1to1_ep_200_rew_989.7217_sr_0.7639725208282471_fr_0.23602740466594696.pth
```

#### 6. Rollout 与评分命令

##### Baseline Rollout

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

python main/rl/eval_rollout.py \
  --tag sharpa_perseq \
  --dexhand sharpa \
  --smooth 0.4
```

##### Baseline Score

```bash
python main/rl/eval_score.py \
  --tag dump_sharpa_perseq_ \
  --dexhand sharpa
```

##### Improved Rollout

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

python main/rl/eval_rollout.py \
  --tag sharpa_improved_1to1 \
  --dexhand sharpa \
  --smooth 0.2 \
  --extra task.env.improvedReward.enabled=true task.env.improvedReward.actionPenalty=0.002 task.env.improvedReward.actionDeltaPenalty=0.004
```

##### Improved Score

```bash
python main/rl/eval_score.py \
  --tag dump_sharpa_improved_1to1_ \
  --dexhand sharpa
```

##### 结果汇总表

```bash
python scripts/sharpa_compare_results.py \
  --baseline-tag dump_sharpa_perseq_ \
  --improved-tag dump_sharpa_improved_1to1_ \
  --baseline-checkpoint "runs/sharpa_perseq_*" \
  --improved-checkpoint "runs/sharpa_improved_1to1_*" \
  --train-trajectories 0f900@0 1c03f@17 2ddc8@2 380a3@2 d6fe3@0 \
  --test-trajectories 0f900@0 1c03f@17 2ddc8@2 380a3@2 d6fe3@0 \
  --out-dir outputs/sharpa_1to1_final_compare
```

#### 7. 当前 Rollout 结果

下列指标来自当前观察到的最新 rollout 目录。对于没有成功 rollout 的序列，官方 `eval_score.py` 不会写出 `eval.json`，因此这些序列没有可用的物体和手部误差指标。

##### 逐序列结果

| 方法 | 序列 | 成功 rollout | 失败 rollout | 成功率 | e_t cm | e_r deg | e_j cm | e_ft cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `0f900@0` | 8 | 504 | 0.0156 | 0.6100 | 16.3303 | 2.8393 | 1.7247 |
| Baseline | `1c03f@17` | 0 | 0 | 0.0000 | N/A | N/A | N/A | N/A |
| Baseline | `2ddc8@2` | 0 | 0 | 0.0000 | N/A | N/A | N/A | N/A |
| Baseline | `380a3@2` | 512 | 0 | 1.0000 | 0.6940 | 3.4000 | 3.4452 | 1.1885 |
| Baseline | `d6fe3@0` | 286 | 226 | 0.5586 | 1.0086 | 18.7077 | 3.0763 | 1.8334 |
| Improved | `0f900@0` | 0 | 512 | 0.0000 | N/A | N/A | N/A | N/A |
| Improved | `1c03f@17` | 0 | 0 | 0.0000 | N/A | N/A | N/A | N/A |
| Improved | `2ddc8@2` | 0 | 0 | 0.0000 | N/A | N/A | N/A | N/A |
| Improved | `380a3@2` | 512 | 0 | 1.0000 | 0.7861 | 2.9980 | 2.5814 | 0.7514 |
| Improved | `d6fe3@0` | 0 | 512 | 0.0000 | N/A | N/A | N/A | N/A |

##### 方法级汇总

这里的 mean score 报告为五个一对一序列的已保存 rollout 成功率均值。物体 pose 和手部误差只在存在官方 `eval.json` 的序列上求平均。

| 方法 | 训练轨迹 | 测试轨迹 | Mean Score | 成功序列 | 物体 Pose 误差 | 手部误差 |
|---|---:|---:|---:|---:|---|---:|
| Sharpa PPO Baseline | 5 | 5 | 0.3148 | 3 / 5 | 0.7709 cm / 12.8127 deg | 3.1202 cm |
| Sharpa PPO Improved | 5 | 5 | 0.2000 | 1 / 5 | 0.7861 cm / 2.9980 deg | 2.5814 cm |

#### 8. 可视化

可视化通过 VNC 从 IsaacGym viewer 外部录制。

推荐用于视频证据的序列：

```text
380a3@2
```

该序列在 baseline 和 improved 中都有成功 rollout。

Improved 可视化命令：

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
export DISPLAY=:1

python main/rl/train.py task=ResDexHand dexhand=sharpa side=LH \
  headless=false display=true num_envs=1 test=true \
  rolloutStateInit=false randomStateInit=false \
  dataIndices=[380a3@2] \
  checkpoint=runs/sharpa_improved_1to1_380a3@2_sharpa_lh__07-05-12-01-27/nn/last_sharpa_improved_1to1_ep_200_rew_2377.7427_sr_0.8480010628700256_fr_0.15199874341487885.pth \
  actionsMovingAverage=0.2 experiment=sharpa_improved_viz \
  save_rollouts=false \
  task.env.improvedReward.enabled=true \
  task.env.improvedReward.actionPenalty=0.002 \
  task.env.improvedReward.actionDeltaPenalty=0.004
```

使用 VNC 屏幕录制 IsaacGym viewer 窗口，并将生成的视频作为 rollout 可视化证据提交。

#### 9. 优化策略与分析

Improved 方法有意保持保守：

- 不改变 PPO 架构；
- 不改变 Sharpa URDF 或物体物理参数；
- 保留现有 tracking observation，其中已经包含 target-current 误差项；
- 通过配置开关控制的 reward 分支增加 action magnitude 和 action delta penalty；
- 通过 `actionsMovingAverage=0.2` 使用更强的动作平滑。

当前结果：Improved 方法在成功的 `380a3@2` 序列上改善了手部/指尖误差，但没有提升五个一对一序列的平均成功率。可能原因包括：

- action/action-delta penalty 对困难序列可能过于保守；
- `2ddc8@2` 即使在 improved checkpoint 元数据中训练成功率也很低；
- 部分序列没有产生已保存 rollout，因此也没有官方 `eval.json`；
- 不同序列的重定向目标质量或 Sharpa mapping 质量可能不均衡。

#### 10. 提交检查清单

最终提交前，验证：

```bash
find runs -path "*sharpa*lh__*/nn/*.pth"
find dumps -path "*dump_sharpa_perseq_*_sharpa_lh__*/rollouts.hdf5"
find dumps -path "*dump_sharpa_improved_1to1_*_sharpa_lh__*/rollouts.hdf5"
find dumps -path "*dump_sharpa_perseq_*_sharpa_lh__*/eval.json"
find dumps -path "*dump_sharpa_improved_1to1_*_sharpa_lh__*/eval.json"
```

同时检查官方评分逻辑没有被修改：

```bash
git diff --name-only
```

最终提交中不应修改 `main/rl/eval_score.py`。如果它出现在 diff 中，应在提交前恢复官方版本。

不要提交硬编码评估输出或手工伪造的轨迹。

## 第 2 部分：hand_hamer - Hand-HaMeR 手部重建流水线

来源：`hand_hamer_pipeline_README.md`

### HaMeR 手部重建增强流水线手册

本文档说明如何在 `HO-Tracker-Baseline-Challenge` 中跑通 HaMeR 手部重建增强项目：从视频抽帧、HaMeR raw baseline、多 GPU 推理、单视角时序增强、多视角融合、指标汇总，到转换为 HO-Tracker 可读取的 pkl 文件。

适用路径：

```text
项目根目录: /root/PIteam/HO-Tracker-Baseline-Challenge
HaMeR 仓库: /root/PIteam/HaMeR
数据目录: /root/PIteam/HO-Tracker-Baseline-Challenge/data/human_demo
```

#### 1. 项目目标与三套输出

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

#### 2. 目录约定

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

#### 3. 环境安装

##### 3.1 创建 conda 环境

HaMeR 建议单独环境，不要和 IsaacGym 环境混用。

```bash
conda create -y -n hamer python=3.10
conda activate hamer
python -m pip install -U pip setuptools wheel
```

##### 3.2 安装 PyTorch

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

##### 3.3 安装 HaMeR 和 ViTPose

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

##### 3.4 下载权重与 MANO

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

##### 3.5 官方 demo smoke test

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

#### 4. 单任务运行

先进入项目根目录：

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate hamer

SESSION=weigh_bread__left__2026_0701_0046_02
CAM=camera_side_1
```

##### 4.1 抽帧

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

##### 4.2 多 GPU HaMeR raw export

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

##### 4.3 单视角 enhanced postprocess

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

##### 4.4 多视角 fused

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

##### 4.5 单任务转换为 HO-Tracker pkl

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

#### 5. 全量运行

##### 5.1 enhanced 全量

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

##### 5.2 multiview 全量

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

##### 5.3 baseline eval 全量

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

##### 5.4 指标汇总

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

##### 5.5 pkl 全量导出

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



#### 6. 常见问题

##### 6.1 MANO 文件缺失

症状：

```text
MANO_RIGHT.pkl not found
```

处理：

```bash
ls -lh /root/PIteam/HaMeR/_DATA/data/mano/MANO_RIGHT.pkl
```

##### 6.2 CUDA / PyTorch 不兼容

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

##### 6.3 视频在 VS Code 里打不开

VS Code 内置播放器更稳定支持 H.264。生成视频时使用：

```bash
ffmpeg -hide_banner -y \
  -framerate 30 \
  -pattern_type glob -i "frame_*_all.jpg" \
  -c:v libx264 -pix_fmt yuv420p out.mp4
```

##### 6.4 multiview 等待不结束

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

##### 6.5 缺少 multiview pkl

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

##### 6.6 路径整理后的注意事项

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

#### 7. 快速检查命令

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

## 第 3 部分：OBJECT_ASSET - 物体形状重建与 IsaacGym Asset

来源：`OBJECT_ASSET_RECONSTRUCTION.md`

### 3.3 Object Shape Reconstruction And IsaacGym Asset

本文档对应 3.3 物体形状重建与 IsaacGym Asset 模块，用于说明当前 `/root/third_part` 中的代码、运行方式、输出文件、几何质量检查、IsaacGym 加载验证和提交前需要补充的证据。

#### 1. 模块目标

本模块目标是从人类操作演示视频中获得被操作物体的 2D mask、3D 模型和运动轨迹，并将模型处理成可被 IsaacGym 加载的物体 asset。

评分要求对应关系：

| 子项 | 分值 | 当前说明 |
|---|---:|---|
| 物体 2D mask | 2 | 使用 SAM2 自动分割，保存可检查的二值 mask |
| 物体 3D 模型与可视化 | 6 | 输出 `.ply`、`.obj`、渲染图或仿真视频 |
| 几何质量 | 2 | 检查 watertight、manifold/winding、面数和尺寸 |
| 几何一致性 | 4 | 通过尺度、比例、主要几何结构和可视化结果说明一致性 |
| IsaacGym asset 化 | 6 | 输出 URDF、visual mesh、collision mesh、质量/惯量设置，并验证可加载 |
| 物体 pose 追踪 | 5 | 输出物体轨迹文件；有 HO-Tracker pose 时读取真实 4x4 pose，否则用 mask 质心估计轨迹 |

#### 2. 代码位置

主要代码位于：

```text
/root/third_part/
├── build_object_asset.py      # 生成 mask、点云/mesh、URDF、pose 轨迹
├── run_smoke.sh               # 一键运行重建流程
├── test_urdf.py               # IsaacGym URDF 加载与 drop-test 验证
├── ASSET_README.md            # 原始说明
├── sam2/                      # SAM2 本地代码与 checkpoint
├── dust3r/                    # DUSt3R 本地代码
├── tmp_out/                   # mask、点云、轨迹等中间结果
└── tmp_assets/                # IsaacGym asset 结果
```

使用的方法：

- SAM2：生成物体 2D mask。
- DUSt3R：从多帧图像估计 3D 点云。
- trimesh：点云转 mesh、凸包/简化、几何质量检查和渲染。
- IsaacGym：加载 URDF asset，进行仿真 drop-test。

#### 3. 物体 2D Mask

`build_object_asset.py` 的主路径使用 SAM2 自动分割：

```text
SAM2AutomaticMaskGenerator
points_per_side = 16
points_per_batch = 64
```

脚本还包含 fallback 逻辑，用于 SAM2 mask 不稳定时提高可用性：

- 背景差分。
- 运动区域 mask。
- skin mask 过滤。
- 连通区域筛选。

mask 定义：

```text
255 = foreground / object
0   = background
```

当前已检查到的 mask 输出位于：

```text
/root/third_part/tmp_out/*/masks/
```

#### 4. 3D 模型与可视化

重建中间结果输出到：

```text
/root/third_part/tmp_out/{object_name}/
```

IsaacGym asset 输出到：

```text
/root/third_part/tmp_assets/{object_name}/
```

关键产物包括：

```text
{object_name}.ply          # 重建点云/表面模型
visual.obj                 # 可视化 mesh
collision.obj              # 碰撞 mesh
{object_name}.urdf         # IsaacGym 加载入口
render_view_*.png          # 多视角渲染图，如已生成
*_drop_*cycles.mp4         # IsaacGym drop-test 视频，如已生成
```

当前目录中已发现的可视化证据：

```text
/root/third_part/tmp_assets/pipette/render_view_00.png
/root/third_part/tmp_assets/pipette/render_view_01.png
/root/third_part/tmp_assets/pipette/render_view_02.png
/root/third_part/tmp_assets/pipette/render_view_03.png
/root/third_part/tmp_assets/pipette/render_view_04.png
/root/third_part/pipette_drop_2cycles.mp4
```

如果需要补充其他对象的可视化证据，可重新运行渲染或 IsaacGym drop-test。

#### 5. 几何质量检查

使用 `trimesh` 检查当前 asset 的顶点数、面数、watertight、winding consistency 和尺寸。

当前已检查结果：

| Asset Dir | Mesh | Vertices | Faces | Watertight | Winding consistent | Extents m |
|---|---|---:|---:|---|---|---|
| bread | visual.obj | 642 | 1280 | True | True | 0.168 x 0.112 x 0.070 |
| bread | collision.obj | 642 | 1280 | True | True | 0.168 x 0.112 x 0.070 |
| pipette | visual.obj | 48 | 92 | True | True | 0.019178 x 0.019666 x 0.262585 |
| pipette | collision.obj | 48 | 92 | True | True | 0.019178 x 0.019666 x 0.262585 |

当前面数均低于 20000 面，适合作为轻量 IsaacGym asset。若后续生成更高精度模型，应优先提交简化后的 collision mesh，避免 IsaacGym 加载或仿真不稳定。

几何检查命令：

```bash
python3 - <<'PY'
from pathlib import Path
import trimesh

root = Path('/root/third_part/tmp_assets')
for asset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for name in ['visual.obj', 'collision.obj']:
        path = asset_dir / name
        if not path.exists():
            continue
        mesh = trimesh.load_mesh(path, force='mesh')
        print(
            asset_dir.name,
            name,
            'verts=', len(mesh.vertices),
            'faces=', len(mesh.faces),
            'watertight=', bool(mesh.is_watertight),
            'winding=', bool(mesh.is_winding_consistent),
            'extents=', [round(float(x), 6) for x in mesh.extents],
        )
PY
```

#### 6. 几何一致性说明

几何一致性主要从以下方面检查：

- 模型整体尺度由 OBJ 顶点坐标和 `trimesh.extents` 验证。
- visual mesh 与 collision mesh 尺寸一致，避免仿真中视觉模型和碰撞模型严重错位。
- 多视角渲染图用于观察主要几何结构是否与被操作物体类别一致。
- IsaacGym drop-test 用于确认模型尺度、碰撞体和质量设置不会导致明显加载失败或仿真异常。

当前目录中没有看到逐帧人工标注或真实 CAD 尺寸对齐文件，因此报告中不应声称已经完成严格 CAD 级尺寸对齐；更准确的表述是：当前模型满足可加载、面数可控、watertight、尺寸可测量，并通过可视化/仿真进行一致性验证。

#### 7. IsaacGym Asset 化

每个 asset 目录包含：

```text
visual.obj
collision.obj
{object_name}.urdf
```

URDF 中包含：

- visual mesh。
- collision mesh。
- mass。
- inertial block。

`build_object_asset.py` 中有默认质量配置：

```text
bread   mass = 0.12 kg
pipette mass = 0.05 kg
bottle  mass = 0.35 kg
```

说明：

- URDF 中没有写死摩擦系数。
- `test_urdf.py` 中通过 `asset_options.density` 配置加载密度。
- collision mesh 当前采用可加载的简化/凸包 mesh，优先保证 IsaacGym 中可稳定加载和仿真。

#### 8. IsaacGym 加载验证

验证脚本：

```text
/root/third_part/test_urdf.py
```

脚本流程：

1. 创建 IsaacGym PhysX simulation。
2. 加载 `/root/third_part/tmp_assets/{object_name}/{object_name}.urdf`。
3. 将物体从指定高度 drop 到地面。
4. 使用 IsaacGym camera sensor 保存仿真帧。
5. 调用 ffmpeg 编码为 mp4 视频。

运行命令：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

指定密度和循环次数：

```bash
python3 test_urdf.py pipette 1000 2
```

当前已发现的 drop-test 视频：

```text
/root/third_part/pipette_drop_2cycles.mp4
```

如需补齐所有对象的仿真加载证据，应对每个提交 asset 都运行一次 `test_urdf.py` 并保存 mp4。

#### 9. 物体 Pose 追踪

`build_object_asset.py` 会输出物体轨迹相关文件：

```text
object_trajectory.npy
object_trajectory_2d.npy
object_trajectory_timestamps.npy
object_pose.npy
camera_intr.npy
camera_extr.npy
```

pose 来源有两种：

1. 如果提供 HO-Tracker `pose_3d.hdf5`，脚本读取其中的 `obj/pose/obj_transf` 作为物体 4x4 pose。
2. 如果没有 `pose_3d.hdf5`，脚本使用 2D mask 质心、相机内参和外参估计 3D 平移轨迹；旋转部分使用 identity。

因此报告中需要区分：有 `pose_3d.hdf5` 的结果可称为读取 HO-Tracker 物体轨迹；没有 `pose_3d.hdf5` 的结果只能称为基于 mask 质心和相机参数的估计轨迹。

#### 10. 复现命令

一键入口：

```bash
cd /root/third_part

bash run_smoke.sh <object_name> <frame_folder> [device] [camera_calib_dir] [pose_3d_path]
```

示例：

```bash
bash run_smoke.sh bread /path/to/frame_folder cuda
```

带相机标定和 HO-Tracker pose：

```bash
bash run_smoke.sh bread \
  /path/to/session/video/camera_side_1.mp4 \
  cuda \
  /path/to/session/camera_calib/camera_side_1 \
  /path/to/session/pose_3d.hdf5
```

直接运行主脚本：

```bash
python3 /root/third_part/build_object_asset.py \
  --object_name bread \
  --frame_folder /path/to/frame_folder_or_video \
  --output_root /root/third_part/tmp_out \
  --asset_root /root/third_part/tmp_assets \
  --device cuda \
  --verbose
```

IsaacGym 加载验证：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

#### 11. 当前已检查产物

当前 `/root/third_part` 下已检查到以下类型的产物：

| Asset Dir | Mask | PLY | OBJ/URDF | Render PNG | Drop-test MP4 | Pose Files |
|---|---:|---|---|---|---|---|
| bread | 20 frames | yes | yes | not found | not found | yes |
| pipette | 33 frames | yes | yes | yes | yes | yes |

当前命令输出中没有看到完整 bottle `tmp_out` / `tmp_assets` 产物，因此本文档不把 bottle 写成已完成结果。若后续补齐，只需按同一流程生成 mask、PLY、OBJ/URDF、render/drop-test 和 pose 文件。

#### 12. 已知限制与补充建议

- 当前已有 asset 可以检查 mesh、URDF 和部分可视化证据，但并非所有 asset 都已有 render png 和 drop-test mp4。
- 若没有 HO-Tracker `pose_3d.hdf5`，物体轨迹是估计结果，不应写成真实完整 6D pose 恢复。
- 当前 visual mesh 和 collision mesh 尺寸一致，稳定性较好；若后续使用更复杂 mesh，应检查 collision mesh 面数和 IsaacGym 加载速度。
- 提交前建议为每个最终提交物体补齐至少一组多视角渲染图或 IsaacGym drop-test 视频。

#### 13. 提交前检查清单

文件完整性：

```bash
find /root/third_part/tmp_out -maxdepth 3 -type f
find /root/third_part/tmp_assets -maxdepth 2 -type f
```

几何质量：

```bash
python3 - <<'PY'
from pathlib import Path
import trimesh

root = Path('/root/third_part/tmp_assets')
for asset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for name in ['visual.obj', 'collision.obj']:
        path = asset_dir / name
        if not path.exists():
            continue
        mesh = trimesh.load_mesh(path, force='mesh')
        print(asset_dir.name, name)
        print('  vertices:', len(mesh.vertices))
        print('  faces:', len(mesh.faces))
        print('  watertight:', mesh.is_watertight)
        print('  winding_consistent:', mesh.is_winding_consistent)
        print('  extents:', mesh.extents)
PY
```

IsaacGym 加载：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

建议提交内容：

- `/root/third_part/build_object_asset.py`
- `/root/third_part/run_smoke.sh`
- `/root/third_part/test_urdf.py`
- `/root/third_part/tmp_out/{object_name}/masks/`
- `/root/third_part/tmp_out/{object_name}/{object_name}.ply`
- `/root/third_part/tmp_out/{object_name}/object_trajectory*.npy`
- `/root/third_part/tmp_out/{object_name}/camera_intr.npy`
- `/root/third_part/tmp_out/{object_name}/camera_extr.npy`
- `/root/third_part/tmp_assets/{object_name}/visual.obj`
- `/root/third_part/tmp_assets/{object_name}/collision.obj`
- `/root/third_part/tmp_assets/{object_name}/{object_name}.urdf`
- 多视角渲染图或 IsaacGym drop-test mp4

## 第 4 部分：integrated - 集成流水线

来源：`integrated_pipeline_README.md`

### 三模块集成 Pipeline 运行手册

本文档说明如何把当前已经完成的三个模块接成一条可执行路线：

```text
human_demo session
-> hand pkl
-> object asset + object trajectory
-> integrated HO-Tracker sample
-> Sharpa retarget opt.pkl
-> Sharpa train / rollout / score
```

本手册只描述集成方法和命令，不要求把三个模块互相 `import`。推荐做法是新增一层“统一样本构建层”，让 HaMeR 手部模块、third_part 物体模块、HO-Tracker/Sharpa 追踪模块继续使用各自环境运行，最后通过 HO-Tracker sample 格式连接。

#### 1. 当前模块状态

##### 1.1 手部 HaMeR 模块

当前手部模块已经能输出三套 HO-Tracker 可读取的 sample：

```text
data/HO-Tracker/data/test_sample/h1o1/hamer_baseline_<session>@0/
data/HO-Tracker/data/test_sample/h1o1/hamer_enhanced_<session>@0/
data/HO-Tracker/data/test_sample/h1o1/hamer_multiview_<session>@0/
```

主要来源脚本：

```text
scripts/hand_hamer/export_hamer_to_hotracker_sample.py
```

它已经支持：

```bash
--source-kind baseline
--source-kind enhanced
--source-kind multiview
```

注意：这个脚本目前生成的是 HaMeR 手部结果到 HO-Tracker sample 的桥接文件。它会生成 `left_hand.pkl/right_hand.pkl` 和 `left_obj.pkl/right_obj.pkl`，但 object URDF 仍来自官方模板 sample，并不是 third_part 重建出的物体 asset。

##### 1.2 物体 asset 模块

物体模块位于：

```text
/root/third_part
```

核心脚本：

```text
/root/third_part/build_object_asset.py
```

典型输出：

```text
/root/third_part/tmp_out/<object>/
  <object>.ply
  masks/frame_XXXX_mask.png
  camera_intr.npy
  camera_extr.npy
  object_trajectory.npy
  object_trajectory_2d.npy
  object_trajectory_timestamps.npy
  object_pose.npy

/root/third_part/tmp_assets/<object>/
  visual.obj
  collision.obj
  <object>.urdf
  render_view_00.png
  render_view_01.png
  ...
```

当前已知至少已有：

```text
/root/third_part/tmp_assets/pipette/
```

如果要跑 bread/bottle，需要先按对应 session 生成：

```text
/root/third_part/tmp_assets/bread/
/root/third_part/tmp_assets/bottle/
```

##### 1.3 Sharpa / HO-Tracker 追踪模块

关键入口：

```text
main/dataset/mano2dexhand.py
main/rl/train.py
main/rl/eval_rollout.py
main/rl/eval_score.py
```

Sharpa dexhand 已注册：

```text
sharpa_lh
sharpa_rh
```

调用时使用：

```bash
--dexhand sharpa
```

左右手侧在训练配置里使用：

```text
side=LH
side=RH
side=BiH
```

#### 2. 最关键的接线规则

HO-Tracker loader 不会随便读取 URDF。它的逻辑是：

```text
在 <side>_urdf/ 下找第一个 .ply 或 .obj
把这个 mesh 文件路径的后缀替换成 .urdf
把得到的 .urdf 作为 obj_urdf_path
```

也就是说，如果目录里是：

```text
left_urdf/
  visual.obj
  collision.obj
  pipette.urdf
```

loader 很可能先读到 `visual.obj`，然后推导出：

```text
left_urdf/visual.urdf
```

这会失败，因为真实 URDF 叫 `pipette.urdf`。

所以 integrated sample 里必须规范成顶层只有一个可被 HO-Tracker glob 到的 mesh：

```text
left_urdf/
  scan.obj
  scan.urdf
  collision/
    collision.obj
```

或右手：

```text
right_urdf/
  scan.obj
  scan.urdf
  collision/
    collision.obj
```

并且 `scan.urdf` 里引用：

```xml
<mesh filename="scan.obj" scale="1 1 1"/>
<mesh filename="collision/collision.obj" scale="1 1 1"/>
```

这是统一样本构建层必须做的第一件事。

#### 3. 推荐新增的 connector 层

已新增目录：

```text
scripts/pipeline/
```

当前 connector 脚本如下：

```text
scripts/pipeline/build_integrated_samples.py
scripts/pipeline/validate_integrated_samples.py
scripts/pipeline/run_object_assets_all.sh
scripts/pipeline/run_sharpa_retarget_all.sh
scripts/pipeline/run_sharpa_train_eval_all.sh
```

##### 3.1 build_integrated_samples.py

职责：把已有 hand pkl、pose_3d 物体轨迹、third_part object asset 拼成新的 HO-Tracker sample。

输入接口：

```bash
python scripts/pipeline/build_integrated_samples.py \
  --session weigh_bread__left__2026_0701_0046_02 \
  --hand-method enhanced \
  --object-name bread \
  --data-type h1o1 \
  --side left \
  --split test
```

读取：

```text
data/HO-Tracker/data/test_sample/<data_type>/hamer_<method>_<session>@0/<side>_hand.pkl
data/human_demo/<session>/pose_3d.hdf5
/root/third_part/tmp_assets/<object_name>/visual.obj
/root/third_part/tmp_assets/<object_name>/collision.obj
/root/third_part/tmp_assets/<object_name>/<object_name>.urdf
```

输出：

```text
data/HO-Tracker/data/test_sample/<data_type>/pipeline_<method>_<session>@0/
  <side>_hand.pkl
  <side>_obj.pkl
  <side>_urdf/
    scan.obj
    scan.urdf
    collision/
      collision.obj
  manifest.json
```

第一版行为建议：

```text
1. 直接复制 hamer_<method>_<session>@0 的 <side>_hand.pkl。
2. 从 data/human_demo/<session>/pose_3d.hdf5 读取 obj_transf，生成 <side>_obj.pkl。
3. 复制 third_part 的 visual.obj 为 scan.obj。
4. 复制 third_part 的 collision.obj 为 collision/collision.obj。
5. 生成新的 scan.urdf，不直接复制 <object>.urdf。
6. 写 manifest.json，记录 hand_method/object_name/source paths/frame_count/side/data_type。
```

##### 3.2 validate_integrated_samples.py

职责：在 retarget/train 前做轻量检查。

命令形状：

```bash
python scripts/pipeline/validate_integrated_samples.py \
  --sample-id pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0 \
  --data-type h1o1 \
  --side left
```

检查项：

```text
1. <side>_hand.pkl 可 pickle load。
2. <side>_obj.pkl 可 pickle load。
3. hand 和 object trajectory 帧数一致，或 object 可安全截断到 hand 长度。
4. <side>_urdf/scan.obj 存在。
5. <side>_urdf/scan.urdf 存在。
6. scan.urdf 内引用 scan.obj 和 collision/collision.obj。
7. HOTrackerLH/HOTrackerRH 能通过 __getitem__ 读取该 sample。
```

##### 3.3 run_object_assets_all.sh

职责：按 session 推断物体类别并批量生成 object asset。

推荐映射：

```text
weigh_bread* -> bread
grasp_drink* -> bottle
weigh_drink* -> bottle
pipette_* -> pipette
grasp_pipette_* -> pipette
```

单个命令形状：

```bash
cd /root/third_part
conda activate hamer

SESSION=weigh_bread__left__2026_0701_0046_02
OBJECT=bread
CAM=camera_side_1
ROOT=/root/PIteam/HO-Tracker-Baseline-Challenge

python /root/third_part/build_object_asset.py \
  --object_name "$OBJECT" \
  --frame_folder "${ROOT}/data/human_demo/${SESSION}/video/${CAM}.mkv" \
  --pose_3d_path "${ROOT}/data/human_demo/${SESSION}/pose_3d.hdf5" \
  --camera_calib_dir "${ROOT}/data/human_demo/${SESSION}/camera_calib/${CAM}" \
  --output_root /root/third_part/tmp_out \
  --asset_root /root/third_part/tmp_assets \
  --max_frames 50 \
  --device auto
```

说明：

```text
1. 第一版建议使用 camera_side_1 生成 asset。
2. object trajectory 优先来自 pose_3d.hdf5。
3. 如果 SAM2/DUSt3R 不可用，脚本会走参数化几何 fallback。
4. 对 Sharpa tracking 来说，第一版重点是 asset 能被 IsaacGym 加载，不是几何最优。
```

##### 3.4 run_sharpa_retarget_all.sh

职责：对 integrated sample 批量生成 Sharpa retarget `opt.pkl`。

单个命令形状：

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate maniptrans
export PYTHONPATH=.:$PYTHONPATH

SAMPLE=pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0

python main/dataset/mano2dexhand.py \
  --data_idx "$SAMPLE" \
  --side left \
  --dexhand sharpa \
  --headless \
  --iter 7000
```

预期输出位置：

```text
data/retargeting/HO-Tracker/mano2sharpa_lh/data/HO-Tracker/data/test_sample/h1o1/<sample>/opt.pkl
```

右手任务使用：

```bash
--side right
```

##### 3.5 run_sharpa_train_eval_all.sh

职责：训练、rollout、score。

单条短训练 smoke test：

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge
conda activate maniptrans
export PYTHONPATH=.:$PYTHONPATH

SAMPLE=pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0

CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=sharpa \
  side=LH \
  headless=true \
  num_envs=1024 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  dataIndices=[$SAMPLE] \
  actionsMovingAverage=0.4 \
  experiment=pipeline_enhanced_smoke \
  max_iterations=200
```

正式训练命令形状：

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=sharpa \
  side=LH \
  headless=true \
  num_envs=4096 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  dataIndices=[$SAMPLE] \
  actionsMovingAverage=0.4 \
  experiment=pipeline_enhanced
```

rollout：

```bash
python main/rl/eval_rollout.py \
  --tag pipeline_enhanced \
  --dexhand sharpa \
  --gpu_id 0
```

score：

```bash
python main/rl/eval_score.py \
  --tag dump_pipeline_enhanced_ \
  --dexhand sharpa
```

注意：`eval_score.py` 的 `--tag` 默认形状是 `dump_baseline_`，所以 pipeline 实验建议统一用：

```text
train experiment = pipeline_<method>
eval_score tag    = dump_pipeline_<method>_
```

#### 4. 第一版最小闭环：抓面包单任务

推荐先跑：

```bash
SESSION=weigh_bread__left__2026_0701_0046_02
METHOD=enhanced
OBJECT=bread
DATA_TYPE=h1o1
SIDE=left
CAM=camera_side_1
ROOT=/root/PIteam/HO-Tracker-Baseline-Challenge
```

##### 4.1 检查 HaMeR hand pkl 是否存在

```bash
ls -lh "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_hand.pkl"
ls -lh "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_obj.pkl"
ls -la "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_urdf"
```

如果不存在，先回到 HaMeR 手部手册运行 pkl export。

##### 4.2 生成或检查 object asset

```bash
ls -la /root/third_part/tmp_assets/${OBJECT}
```

如果没有 `bread` asset：

```bash
cd /root/third_part
conda activate hamer

python /root/third_part/build_object_asset.py \
  --object_name "$OBJECT" \
  --frame_folder "${ROOT}/data/human_demo/${SESSION}/video/${CAM}.mkv" \
  --pose_3d_path "${ROOT}/data/human_demo/${SESSION}/pose_3d.hdf5" \
  --camera_calib_dir "${ROOT}/data/human_demo/${SESSION}/camera_calib/${CAM}" \
  --output_root /root/third_part/tmp_out \
  --asset_root /root/third_part/tmp_assets \
  --max_frames 50 \
  --device auto
```

检查输出：

```bash
ls -lh /root/third_part/tmp_assets/${OBJECT}/visual.obj
ls -lh /root/third_part/tmp_assets/${OBJECT}/collision.obj
ls -lh /root/third_part/tmp_assets/${OBJECT}/${OBJECT}.urdf
```

##### 4.3 构建 integrated sample

运行：

```bash
cd "$ROOT"
conda activate maniptrans
export PYTHONPATH=.:$PYTHONPATH

python scripts/pipeline/build_integrated_samples.py \
  --session "$SESSION" \
  --hand-method "$METHOD" \
  --object-name "$OBJECT" \
  --data-type "$DATA_TYPE" \
  --side "$SIDE" \
  --split test
```

目标输出：

```text
data/HO-Tracker/data/test_sample/h1o1/pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0/
  left_hand.pkl
  left_obj.pkl
  left_urdf/
    scan.obj
    scan.urdf
    collision/
      collision.obj
  manifest.json
```

##### 4.4 验证 integrated sample

运行：

```bash
python scripts/pipeline/validate_integrated_samples.py \
  --sample-id "pipeline_${METHOD}_${SESSION}@0" \
  --data-type "$DATA_TYPE" \
  --side "$SIDE"
```

最低验收：

```text
hand pkl load ok
obj pkl load ok
scan.obj exists
scan.urdf exists
HOTrackerLH __getitem__ ok
```

##### 4.5 Sharpa retarget

```bash
SAMPLE=pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0

python main/dataset/mano2dexhand.py \
  --data_idx "$SAMPLE" \
  --side left \
  --dexhand sharpa \
  --headless \
  --iter 7000
```

检查：

```bash
find data/retargeting/HO-Tracker -path "*${SAMPLE}*/opt.pkl" -print
```

##### 4.6 Sharpa short train / rollout / score

短训练：

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=sharpa \
  side=LH \
  headless=true \
  num_envs=1024 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  dataIndices=[$SAMPLE] \
  actionsMovingAverage=0.4 \
  experiment=pipeline_enhanced_smoke \
  max_iterations=200
```

rollout：

```bash
python main/rl/eval_rollout.py \
  --tag pipeline_enhanced_smoke \
  --dexhand sharpa \
  --gpu_id 0
```

score：

```bash
python main/rl/eval_score.py \
  --tag dump_pipeline_enhanced_smoke_ \
  --dexhand sharpa
```

#### 5. h1o1 全量执行顺序

第一版建议只做 h1o1 单手任务，把 pipeline 接通后再扩展 h2o2。

##### 5.1 确认所有 hand pkl

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

find data/HO-Tracker/data/test_sample/h1o1 \
  -maxdepth 1 \
  -type d \
  -name "hamer_enhanced_*@0" \
  | sort
```

建议优先方法：

```text
enhanced
```

对比方法：

```text
baseline
multiview
```

##### 5.2 批量生成 object asset

推荐 session 到 object 的映射：

```text
weigh_bread* -> bread
grasp_drink* -> bottle
weigh_drink* -> bottle
pipette_* -> pipette
grasp_pipette_* -> pipette
```

第一版可以每个 object 只生成一次共享 asset：

```text
/root/third_part/tmp_assets/bread
/root/third_part/tmp_assets/bottle
/root/third_part/tmp_assets/pipette
```

如果后续要更严谨，可以改成每个 session 单独 asset：

```text
/root/third_part/tmp_assets/<session>/
```

但这会让 sample builder 的 `--object-name` 语义变复杂，第一版不建议。

##### 5.3 批量构建 integrated sample

目标命名：

```text
pipeline_baseline_<session>@0
pipeline_enhanced_<session>@0
pipeline_multiview_<session>@0
```

每个 sample 结构：

```text
data/HO-Tracker/data/test_sample/h1o1/pipeline_<method>_<session>@0/
  left_hand.pkl 或 right_hand.pkl
  left_obj.pkl 或 right_obj.pkl
  left_urdf/ 或 right_urdf/
    scan.obj
    scan.urdf
    collision/
      collision.obj
  manifest.json
```

##### 5.4 批量 retarget

每个样本根据 side 运行：

```bash
python main/dataset/mano2dexhand.py \
  --data_idx "$SAMPLE" \
  --side "$SIDE" \
  --dexhand sharpa \
  --headless \
  --iter 7000
```

side 映射：

```text
left  -> --side left, train side=LH
right -> --side right, train side=RH
```

##### 5.5 批量训练评测

建议先按 method 分组：

```text
pipeline_baseline
pipeline_enhanced
pipeline_multiview
```

单方法正式训练命令形状：

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=sharpa \
  side=LH \
  headless=true \
  num_envs=4096 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  dataIndices=[$SAMPLE] \
  actionsMovingAverage=0.4 \
  experiment=pipeline_enhanced
```

全量 rollout：

```bash
python main/rl/eval_rollout.py \
  --tag pipeline_enhanced \
  --dexhand sharpa \
  --gpu_id 0
```

全量 score：

```bash
python main/rl/eval_score.py \
  --tag dump_pipeline_enhanced_ \
  --dexhand sharpa
```

#### 6. h2o2 双手任务处理建议

h2o2 不建议作为第一版 pipeline 的入口。原因：

```text
1. 双手任务需要同时生成 right_hand.pkl 和 left_hand.pkl。
2. retarget 需要 BiH 训练/评测路径。
3. multiview pkl 当前使用 fused joints + reference enhanced MANO pose/betas，不是完整 multiview MANO refit。
4. object/hand 时间长度、左右手有效帧和遮挡情况都更复杂。
```

第二阶段再处理 h2o2：

```text
1. 先确认 h2o2 的 hamer_baseline/enhanced/multiview sample 是否左右手字段完整。
2. 构建 pipeline_<method>_<session>@0 时同时写 right_* 和 left_*。
3. 同时规范 right_urdf/ 和 left_urdf/，或按官方 h2o2 样例保持两套 object asset。
4. retarget 分别确认 mano2sharpa_rh 和 mano2sharpa_lh 是否都有 opt.pkl。
5. train 使用 side=BiH。
```

BiH 训练命令形状：

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=sharpa \
  side=BiH \
  headless=true \
  num_envs=4096 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  dataIndices=[$SAMPLE] \
  actionsMovingAverage=0.4 \
  experiment=pipeline_enhanced_bih
```

#### 7. 推荐实现优先级

##### 第一优先级：单任务最小闭环

```text
session: weigh_bread__left__2026_0701_0046_02
hand: enhanced
object: bread
data_type: h1o1
side: left
dexhand: sharpa
```

目标：

```text
pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0
-> retarget opt.pkl
-> short train checkpoint
-> rollout hdf5
-> eval score
```

##### 第二优先级：h1o1 全量

```text
pipeline_enhanced_<session>@0
```

先跑 enhanced，全量通了以后再补：

```text
pipeline_baseline_<session>@0
pipeline_multiview_<session>@0
```

##### 第三优先级：方法对比

比较：

```text
baseline vs enhanced vs multiview
```

指标：

```text
success rate
e_t: object translation error
e_r: object rotation error
e_j: hand joint error
e_ft: fingertip error
```

##### 第四优先级：h2o2

等 h1o1 跑通后再做双手任务。

#### 8. 常见问题

##### 8.1 为什么不能直接复制 third_part 的 URDF 目录？

因为 third_part 输出是：

```text
visual.obj
collision.obj
pipette.urdf
```

HO-Tracker loader 可能通过 `visual.obj` 推导 `visual.urdf`，导致找不到 URDF。

集成层必须改成：

```text
scan.obj
scan.urdf
collision/collision.obj
```

##### 8.2 为什么 object trajectory 第一版用 pose_3d.hdf5？

因为 Sharpa tracking 的第一目标是先把 pipeline 接通，object trajectory 使用 GT 可以减少变量。物体 3D 重建的 mesh 先负责 IsaacGym asset 化，trajectory 后续再替换为物体模块估计值做对比。

##### 8.3 enhanced 和 multiview 该选哪个？

第一版推荐：

```text
enhanced
```

原因：

```text
1. 它有时序后处理和质量报告。
2. MANO pose/betas 更直接来自单视角 HaMeR。
3. multiview 当前主要是 fused joints，不是完整 multiview MANO refit。
```

multiview 更适合做对比实验，不建议作为第一版唯一主线。

##### 8.4 retarget 成功但 train 失败怎么办？

优先检查：

```text
1. <side>_urdf/scan.urdf 是否能被 IsaacGym load。
2. scan.urdf 是否引用 scan.obj 和 collision/collision.obj。
3. object mesh 尺度是否是米制。
4. retarget opt.pkl 是否存在。
5. train 的 side 是否和 sample side 一致。
```

##### 8.5 eval_score 找不到结果怎么办？

检查 tag 是否匹配：

```text
train experiment=pipeline_enhanced
eval_rollout --tag pipeline_enhanced
eval_score --tag dump_pipeline_enhanced_
```

`eval_score.py` 搜索的是：

```text
dumps/<TAG>*_<dexhand>_<side>*/rollouts.hdf5
```

所以 `--tag` 通常要带 `dump_` 前缀。

#### 9. 最终交付物

第一版 pipeline 跑通后，应能提交：

```text
data/HO-Tracker/data/test_sample/h1o1/pipeline_enhanced_<session>@0/
data/retargeting/HO-Tracker/mano2sharpa_lh/.../opt.pkl
runs/pipeline_enhanced_.../nn/*.pth
dumps/dump_pipeline_enhanced_.../rollouts.hdf5
dumps/dump_pipeline_enhanced_.../eval.json
```

同时保留对比材料：

```text
outputs/hand_hamer_metrics/hand_metrics_summary.csv
outputs/hand_hamer_hotracker_exports_status.csv
outputs/hand_hamer_enhanced/
outputs/hand_hamer_multiview_fused/
/root/third_part/tmp_assets/<object>/render_view_*.png
```

#### 10. 当前建议

现在不要急着改训练算法。先把以下闭环跑通：

```text
enhanced hand pkl
+ bread asset scan.obj/scan.urdf/collision/collision.obj
+ pose_3d object trajectory
-> pipeline_enhanced_weigh_bread__left__2026_0701_0046_02@0
-> Sharpa retarget
-> short train
-> rollout
-> score
```

这个闭环通了以后，再批量扩展 h1o1，并比较 baseline/enhanced/multiview 三种 hand source 对 Sharpa tracking 分数的影响。

# Sharpa Tracking 可复现性说明

本文档记录当前 Sharpa 灵巧手追踪集成方案、运行命令、checkpoint、rollout 输出和已知限制，用于 3.1 Sharpa Tracking 提交。

## 1. 范围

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

## 2. 代码与 Asset 改动

### Sharpa URDF / Mesh Asset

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

### Dexhand 接口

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

### Task / Env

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

### Improved 方法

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

## 3. 重定向目标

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

## 4. 训练命令

### Baseline：Sharpa PPO 逐序列训练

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

### Improved：Sharpa PPO 逐序列训练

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

## 5. Checkpoints

Checkpoint 存储在 `runs/` 下，并使用项目要求的命名结构：

```text
runs/{tag}_{seq_id}_sharpa_lh__{timestamp}/nn/last_{tag}_ep_{epoch}_rew_{reward}_sr_{success_rate}_fr_{failure_rate}.pth
```

### Baseline Checkpoints

```text
runs/sharpa_perseq_0f900@0_sharpa_lh__07-05-10-18-07/nn/last_sharpa_perseq_ep_100_rew_945.76227_sr_0.2819317579269409_fr_0.7180680632591248.pth
runs/sharpa_perseq_1c03f@17_sharpa_lh__07-05-10-27-58/nn/last_sharpa_perseq_ep_100_rew_883.52234_sr_0.499337762594223_fr_0.5006622076034546.pth
runs/sharpa_perseq_2ddc8@2_sharpa_lh__07-05-10-36-58/nn/last_sharpa_perseq_ep_100_rew_252.39658_sr_0.2800396978855133_fr_0.7199603319168091.pth
runs/sharpa_perseq_380a3@2_sharpa_lh__07-05-10-46-22/nn/last_sharpa_perseq_ep_100_rew_2154.2793_sr_0.8340179324150085_fr_0.16598184406757355.pth
runs/sharpa_perseq_d6fe3@0_sharpa_lh__07-05-10-55-07/nn/last_sharpa_perseq_ep_100_rew_818.0928_sr_0.7191267013549805_fr_0.2808731496334076.pth
```

### Improved Checkpoints

```text
runs/sharpa_improved_1to1_0f900@0_sharpa_lh__07-05-11-40-10/nn/last_sharpa_improved_1to1_ep_200_rew_596.20496_sr_0.26961418986320496_fr_0.7303857207298279.pth
runs/sharpa_improved_1to1_1c03f@17_sharpa_lh__07-05-11-40-18/nn/last_sharpa_improved_1to1_ep_200_rew_579.9747_sr_0.3150531053543091_fr_0.6849468946456909.pth
runs/sharpa_improved_1to1_2ddc8@2_sharpa_lh__07-05-12-01-27/nn/last_sharpa_improved_1to1_ep_200_rew_16.495352_sr_0.006578946951776743_fr_0.9934210777282715.pth
runs/sharpa_improved_1to1_380a3@2_sharpa_lh__07-05-12-01-27/nn/last_sharpa_improved_1to1_ep_200_rew_2377.7427_sr_0.8480010628700256_fr_0.15199874341487885.pth
runs/sharpa_improved_1to1_d6fe3@0_sharpa_lh__07-05-12-01-30/nn/last_sharpa_improved_1to1_ep_200_rew_989.7217_sr_0.7639725208282471_fr_0.23602740466594696.pth
```

## 6. Rollout 与评分命令

### Baseline Rollout

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

python main/rl/eval_rollout.py \
  --tag sharpa_perseq \
  --dexhand sharpa \
  --smooth 0.4
```

### Baseline Score

```bash
python main/rl/eval_score.py \
  --tag dump_sharpa_perseq_ \
  --dexhand sharpa
```

### Improved Rollout

```bash
cd /root/PIteam/HO-Tracker-Baseline-Challenge

python main/rl/eval_rollout.py \
  --tag sharpa_improved_1to1 \
  --dexhand sharpa \
  --smooth 0.2 \
  --extra task.env.improvedReward.enabled=true task.env.improvedReward.actionPenalty=0.002 task.env.improvedReward.actionDeltaPenalty=0.004
```

### Improved Score

```bash
python main/rl/eval_score.py \
  --tag dump_sharpa_improved_1to1_ \
  --dexhand sharpa
```

### 结果汇总表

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

## 7. 当前 Rollout 结果

下列指标来自当前观察到的最新 rollout 目录。对于没有成功 rollout 的序列，官方 `eval_score.py` 不会写出 `eval.json`，因此这些序列没有可用的物体和手部误差指标。

### 逐序列结果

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

### 方法级汇总

这里的 mean score 报告为五个一对一序列的已保存 rollout 成功率均值。物体 pose 和手部误差只在存在官方 `eval.json` 的序列上求平均。

| 方法 | 训练轨迹 | 测试轨迹 | Mean Score | 成功序列 | 物体 Pose 误差 | 手部误差 |
|---|---:|---:|---:|---:|---|---:|
| Sharpa PPO Baseline | 5 | 5 | 0.3148 | 3 / 5 | 0.7709 cm / 12.8127 deg | 3.1202 cm |
| Sharpa PPO Improved | 5 | 5 | 0.2000 | 1 / 5 | 0.7861 cm / 2.9980 deg | 2.5814 cm |

## 8. 可视化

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

## 9. 优化策略与分析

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

## 10. 提交检查清单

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

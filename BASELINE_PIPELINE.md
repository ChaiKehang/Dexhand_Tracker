# Inspire / Sharpa PPO Baseline

以下命令在 AutoDL、Python 3.8、Isaac Gym Preview 4、RTX 4090 上验证。示例序列为左手单序列 `0f900@0`。

## 实验公平性规则

Baseline 和所有改进方法必须使用相同训练预算：

- PPO 网络随机初始化，不加载任何已有 checkpoint；
- 单次连续训练 `100 epoch`，不得先 smoke 再续训或额外 fine-tune；
- 固定 `num_envs=4096`、`learning_rate=2e-4`、`seed=42` 和 `actionsMovingAverage=0.4`；
- 使用各灵巧手固定的 retargeting（Inspire legacy、Sharpa V2）、同一数据
  `0f900@0` 和相同 PPO 配置；
- 使用 epoch 100 的 final checkpoint 做固定起点、512-rollout 正式评测；
- `runs/` 中存在其他 checkpoint 不影响训练，但训练命令不得提供 `checkpoint=...`。

每次训练都应明确设置 `max_iterations=100` 和 `from_ckpt_epoch=false`，并使用独立的 `experiment` 名称。

## 1. 环境

```bash
# 新建环境；已有 /root/autodl-tmp/envs/maniptrans 时跳过 conda create
source /root/autodl-tmp/miniforge3/etc/profile.d/conda.sh
conda create -y -p /root/autodl-tmp/envs/maniptrans python=3.8.20
conda activate /root/autodl-tmp/envs/maniptrans

# PyTorch 1.13.1 + CUDA 11.7
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  torchaudio==0.13.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# 安装已下载并解压的 Isaac Gym Preview 4
cd /root/autodl-tmp/isaacgym/python
pip install -e .

# 安装项目
cd /root/autodl-tmp/PIteam/HO-Tracker-Baseline-Challenge
pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu117
pip install --no-index --no-cache-dir pytorch3d==0.7.3 \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt1131/download.html
pip install -e .
pip install numpy==1.23.5
```

每次打开新终端：

```bash
source /root/autodl-tmp/miniforge3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/maniptrans
cd /root/autodl-tmp/PIteam/HO-Tracker-Baseline-Challenge
export PYTHONPATH=.:${PYTHONPATH:-}
```

验证环境：

```bash
python -c "from isaacgym import gymapi; import torch, numpy; print(torch.__version__, numpy.__version__)"
```

应包含：

```text
1.13.1+cu117 1.23.5
```

## 2. 数据

从 [HO-Tracker-Challenge](https://huggingface.co/datasets/kelvin34501/HO-Tracker-Challenge) 下载数据并解压到 `data/HO-Tracker`。本例必须存在：

```text
data/HO-Tracker/data/test_sample/h1o1/0f900@0/left_hand.pkl
data/HO-Tracker/data/test_sample/h1o1/0f900@0/left_obj.pkl
data/HO-Tracker/data/test_sample/h1o1/0f900@0/left_urdf/scan.urdf
data/HO-Tracker/data/test_sample/h1o1/0f900@0/left_urdf/scan.ply
```

检查：

```bash
test -f data/HO-Tracker/data/test_sample/h1o1/0f900@0/left_hand.pkl \
  && echo "data OK"
```

## 3. Inspire

### 3.1 重定向

```bash
python main/dataset/mano2dexhand.py \
  --data_idx '0f900@0' \
  --side left \
  --dexhand inspire \
  --headless \
  --iter 7000
```

输出：

```text
data/retargeting/HO-Tracker/mano2inspire_lh/test_sample/h1o1/0f900@0/opt.pkl
```

### 3.2 PPO 训练

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=inspire \
  side=LH \
  headless=true \
  num_envs=4096 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  rolloutStateInit=false \
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  experiment=course_inspire_baseline \
  max_iterations=100 \
  seed=42 \
  from_ckpt_epoch=false \
  task.env.improvedReward.enabled=false \
  2>&1 | tee logs/course_inspire_baseline.log
```

Checkpoint 保存在 `runs/course_inspire_baseline_*/nn/`。

### 3.3 Rollout 和成功率

```bash
python main/rl/eval_rollout.py \
  --tag course_inspire_baseline \
  --dexhand inspire \
  --smooth 0.4

python main/rl/eval_score.py \
  --tag dump_course_inspire_baseline_ \
  --dexhand inspire
```

本仓库已完成实验结果：

```text
Successful rollouts: 495 / 512
Average success rate: Single hand: 0.967
Average et (cm): 0.222
Average er (degree): 8.495
Average ej (cm): 1.665
Average eft (cm): 1.338
```

完整成功率为 `0.966796875`。

## 4. Sharpa

### 4.1 `_v2` 重定向

```bash
python main/dataset/mano2dexhand.py \
  --data_idx '0f900@0' \
  --side left \
  --dexhand sharpa \
  --headless \
  --iter 7000 \
  --safe_retarget \
  --lock_wrist \
  --output_suffix _v2 \
  --retarget_variant v2
```

输出：

```text
data/retargeting/HO-Tracker/mano2sharpa_lh_v2/test_sample/h1o1/0f900@0/opt.pkl
```

### 4.2 PPO 从零训练 100 epoch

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
  rolloutStateInit=false \
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  experiment=course_sharpa_v2_direct100_s42 \
  max_iterations=100 \
  seed=42 \
  retargetSuffix=_v2 \
  retargetVariant=v2 \
  from_ckpt_epoch=false \
  task.env.improvedReward.enabled=false \
  2>&1 | tee logs/course_sharpa_v2_direct100_s42.log
```

Checkpoint 保存在 `runs/course_sharpa_v2_direct100_s42_*/nn/`。

### 4.3 Rollout 和成功率

```bash
python main/rl/eval_rollout.py \
  --tag course_sharpa_v2_direct100_s42 \
  --dexhand sharpa \
  --smooth 0.4 \
  --extra retargetSuffix=_v2 retargetVariant=v2

python main/rl/eval_score.py \
  --tag dump_course_sharpa_v2_direct100_s42_ \
  --dexhand sharpa
```

本仓库已完成实验结果：

```text
Successful rollouts: 457 / 512
Average success rate: Single hand: 0.893
Average et (cm): 0.339
Average er (degree): 10.247
Average ej (cm): 2.156
Average eft (cm): 1.400
```

完整成功率为 `0.892578125`。这是从随机初始化、单次连续训练 100 epoch 得到的公平 Sharpa V2 baseline。GPU PhysX 仍可能产生小幅波动。

## 5. 阶段 B：阶段感知接触奖励

阶段 B 不改变 observation、action、PPO 网络或重定向轨迹，只替换训练奖励中的指尖力项：

- 根据参考轨迹中指尖到物体的距离估计“应该接触”的概率；
- 根据仿真指尖力估计“实际接触”的概率，并奖励两者一致；
- 仅在参考轨迹进入抓取阶段时加强物体位置和旋转保持；
- 对超过 `10 N` 的指尖力施加惩罚，避免用持续增大接触力刷奖励。

阶段 B 默认关闭，因此第 3、4 节 baseline 不受影响。两种灵巧手共享下面
这些接触判定参数，但四个奖励权重分别调节：

```text
referenceContactDistance=0.025
referenceDistanceTemperature=0.003
contactForceThreshold=0.5
contactForceTemperature=0.25
maxContactForce=10.0
minimumReferenceContacts=1.5
phaseTemperature=0.25
```

### 5.1 Inspire 阶段 B

沿用第 3.1 节生成的 Inspire 重定向文件。

最佳配置为 **I3 强接触**：

```text
contactWeight=2.0
objectHoldWeight=2.0
objectRotationHoldWeight=0.5
forcePenaltyWeight=0.5
```

#### 5.1.1 PPO 从零训练 100 epoch

```bash
CUDA_VISIBLE_DEVICES=0 python main/rl/train.py \
  task=ResDexHand \
  dexhand=inspire \
  side=LH \
  headless=true \
  num_envs=4096 \
  learning_rate=2e-4 \
  test=false \
  randomStateInit=true \
  rolloutStateInit=false \
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  max_iterations=100 \
  seed=42 \
  from_ckpt_epoch=false \
  task.env.improvedReward.enabled=false \
  task.env.phaseAwareReward.enabled=true \
  task.env.phaseAwareReward.contactWeight=2.0 \
  task.env.phaseAwareReward.objectHoldWeight=2.0 \
  task.env.phaseAwareReward.objectRotationHoldWeight=0.5 \
  task.env.phaseAwareReward.forcePenaltyWeight=0.5 \
  experiment=inspire_b_i3_contact_c2_h2_r05_f05_direct100_s42 \
  2>&1 | tee logs/inspire_b_i3_contact_c2_h2_r05_f05_direct100_s42.log
```

Checkpoint 保存在
`runs/inspire_b_i3_contact_c2_h2_r05_f05_direct100_s42_*/nn/`。

#### 5.1.2 Rollout 和成功率

`eval_rollout.py` 会选择文件名中 epoch 最大的 checkpoint；本实验应为 epoch 100。脚本内部固定生成 512 条 rollout，并设置 `save_successful_rollouts_only=false`，因此失败轨迹也会计入成功率分母。

```bash
python main/rl/eval_rollout.py \
  --tag inspire_b_i3_contact_c2_h2_r05_f05_direct100_s42 \
  --dexhand inspire \
  --smooth 0.4 \
  --extra \
    task.env.improvedReward.enabled=false \
    task.env.phaseAwareReward.enabled=true \
    task.env.phaseAwareReward.contactWeight=2.0 \
    task.env.phaseAwareReward.objectHoldWeight=2.0 \
    task.env.phaseAwareReward.objectRotationHoldWeight=0.5 \
    task.env.phaseAwareReward.forcePenaltyWeight=0.5

python main/rl/eval_score.py \
  --tag dump_inspire_b_i3_contact_c2_h2_r05_f05_direct100_s42_ \
  --dexhand inspire
```

本仓库已经完成 Inspire 阶段 B 的正式实验：

```text
Successful rollouts: 507 / 512
Average success rate: Single hand: 0.990
Average et (cm): 0.222
Average er (degree): 8.856
Average ej (cm): 1.711
Average eft (cm): 1.493
```

完整成功率为 `0.990234375`。相同评测预算下，Inspire baseline 为
`495/512 = 0.966796875`，I3 提高 `2.34375` 个成功率百分点；但旋转、
关节和指尖误差略有增加，因此结论应表述为“成功率提高”，而不是所有跟踪
指标都提高。

### 5.2 Sharpa 阶段 B

沿用第 4.1 节生成的 Sharpa V2 重定向文件。

最佳配置为 **B2 强保持**：

```text
contactWeight=1.0
objectHoldWeight=4.0
objectRotationHoldWeight=1.0
forcePenaltyWeight=0.5
```

#### 5.2.1 PPO 从零训练 100 epoch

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
  rolloutStateInit=false \
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  max_iterations=100 \
  seed=42 \
  retargetSuffix=_v2 \
  retargetVariant=v2 \
  from_ckpt_epoch=false \
  task.env.improvedReward.enabled=false \
  task.env.phaseAwareReward.enabled=true \
  task.env.phaseAwareReward.contactWeight=1.0 \
  task.env.phaseAwareReward.objectHoldWeight=4.0 \
  task.env.phaseAwareReward.objectRotationHoldWeight=1.0 \
  task.env.phaseAwareReward.forcePenaltyWeight=0.5 \
  experiment=course_sharpa_b_hold_c1_h4_r1_f05_direct100_s42 \
  2>&1 | tee logs/course_sharpa_b_hold_c1_h4_r1_f05_direct100_s42.log
```

Checkpoint 保存在 `runs/course_sharpa_b_hold_c1_h4_r1_f05_direct100_s42_*/nn/`。

#### 5.2.2 Rollout 和成功率

```bash
python main/rl/eval_rollout.py \
  --tag course_sharpa_b_hold_c1_h4_r1_f05_direct100_s42 \
  --dexhand sharpa \
  --smooth 0.4 \
  --extra \
    retargetSuffix=_v2 \
    retargetVariant=v2 \
    task.env.improvedReward.enabled=false \
    task.env.phaseAwareReward.enabled=true \
    task.env.phaseAwareReward.contactWeight=1.0 \
    task.env.phaseAwareReward.objectHoldWeight=4.0 \
    task.env.phaseAwareReward.objectRotationHoldWeight=1.0 \
    task.env.phaseAwareReward.forcePenaltyWeight=0.5

python main/rl/eval_score.py \
  --tag dump_course_sharpa_b_hold_c1_h4_r1_f05_direct100_s42_ \
  --dexhand sharpa
```

本仓库已经完成 Sharpa 阶段 B 的正式实验：

```text
Successful rollouts: 506 / 512
Average success rate: Single hand: 0.988
Average et (cm): 0.286
Average er (degree): 8.009
Average ej (cm): 2.135
Average eft (cm): 1.438
```

完整成功率为 `0.98828125`。

### 5.3 最终结果

四组均从随机网络开始，单次连续训练 100 epoch，并使用 epoch-100
checkpoint 做 512-rollout 正式评测。

| 灵巧手 | 方法 | 接触 | 位置保持 | 旋转保持 | 过力惩罚 | 成功数 | 成功率 | et (cm) | er (°) | ej (cm) | eft (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inspire | Baseline | — | — | — | — | 495/512 | 96.6797% | 0.222 | 8.495 | 1.665 | 1.338 |
| Inspire | I3 强接触 | 2 | 2 | 0.5 | 0.5 | **507/512** | **99.0234%** | 0.222 | 8.856 | 1.711 | 1.493 |
| Sharpa | V2 Baseline | — | — | — | — | 457/512 | 89.2578% | 0.339 | 10.247 | 2.156 | **1.400** |
| Sharpa | B2 强保持 | 1 | 4 | 1 | 0.5 | **506/512** | **98.8281%** | **0.286** | **8.009** | **2.135** | 1.438 |

Sharpa B2 相对 baseline 提高 `9.5703125` 个成功率百分点，失败数从
55 降到 6。以上结果只覆盖一个序列 `0f900@0` 和一个 seed 42，不能直接
推广到完整数据集。

### 5.4 精选实验产物

用于复核的 epoch-100 checkpoint、配置、`eval.json` 和文本日志位于：

```text
artifacts/inspire/baseline/
artifacts/inspire/stage_b_i3/
artifacts/sharpa/baseline_v2/
artifacts/sharpa/stage_b_b2/
```

原始 `rollouts.hdf5` 单个约 1--1.8 GB，不提交 Git；需要时按本节命令
重新生成。

## 6. 改进方法的训练要求

所有 observation、action、reward、网络或训练课程改进，都必须复制第 4.2 节的训练预算，只改变待验证因素。每个方法使用新的实验名，从随机网络开始连续训练 100 epoch，不允许加载 baseline 或其他改进方法的 checkpoint。正式比较统一使用 epoch-100 final checkpoint 和固定起点 512-rollout 评测。

## 7. 输出位置

```text
data/retargeting/   重定向轨迹
runs/               PPO checkpoint
dumps/              rollout 和 eval.json
logs/               可选日志
```

这些目录由命令生成且被 `.gitignore` 排除。Git 仓库只保存源码、配置、脚本、文档及机器人资产；HO-Tracker 数据、Isaac Gym、checkpoint 和 rollout 需单独准备。

# Inspire / Sharpa PPO Baseline

以下命令在 AutoDL、Python 3.8、Isaac Gym Preview 4、RTX 4090 上验证。示例序列为左手单序列 `0f900@0`。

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
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  experiment=course_inspire_baseline \
  max_iterations=100 \
  seed=42 \
  task.env.improvedReward.enabled=false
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
Average success rate: Single hand: 0.967
Average et (cm): 0.222
Average er (degree): 8.495
Average ej (cm): 1.665
Average eft (cm): 1.338
```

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

### 4.2 PPO 预训练 20 epoch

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
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  experiment=sharpa_v2_smoke \
  max_iterations=20 \
  seed=42 \
  retargetSuffix=_v2 \
  retargetVariant=v2 \
  task.env.improvedReward.enabled=false
```

找到预训练 checkpoint：

```bash
SHARPA_SMOKE_CKPT=$(find runs -type f \
  -path '*sharpa_v2_smoke*/nn/last_sharpa_v2_smoke_ep_20_*.pth' \
  | sort | tail -n 1)
test -n "$SHARPA_SMOKE_CKPT" && echo "$SHARPA_SMOKE_CKPT"
```

### 4.3 PPO 继续训练 100 epoch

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
  'dataIndices=[0f900@0]' \
  actionsMovingAverage=0.4 \
  experiment=course_sharpa_v2 \
  max_iterations=100 \
  seed=42 \
  retargetSuffix=_v2 \
  retargetVariant=v2 \
  "checkpoint=$SHARPA_SMOKE_CKPT" \
  task.env.improvedReward.enabled=false
```

Checkpoint 保存在 `runs/course_sharpa_v2_*/nn/`。

### 4.4 Rollout 和成功率

```bash
python main/rl/eval_rollout.py \
  --tag course_sharpa_v2 \
  --dexhand sharpa \
  --smooth 0.4 \
  --extra retargetSuffix=_v2 retargetVariant=v2

python main/rl/eval_score.py \
  --tag dump_course_sharpa_v2_ \
  --dexhand sharpa
```

本仓库已完成实验结果：

```text
Average success rate: Single hand: 0.873
Average et (cm): 0.338
Average er (degree): 9.315
Average ej (cm): 2.092
Average eft (cm): 1.493
```

同一 checkpoint 重复评估曾得到 `0.898`；GPU PhysX 的结果可能有小幅波动。

## 5. 输出位置

```text
data/retargeting/   重定向轨迹
runs/               PPO checkpoint
dumps/              rollout 和 eval.json
logs/               可选日志
```

这些目录由命令生成且被 `.gitignore` 排除。Git 仓库只保存源码、配置、脚本、文档及机器人资产；HO-Tracker 数据、Isaac Gym、checkpoint 和 rollout 需单独准备。

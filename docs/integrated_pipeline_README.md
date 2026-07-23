# 三模块集成 Pipeline 运行手册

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

## 1. 当前模块状态

### 1.1 手部 HaMeR 模块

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

### 1.2 物体 asset 模块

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

### 1.3 Sharpa / HO-Tracker 追踪模块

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

## 2. 最关键的接线规则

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

## 3. 推荐新增的 connector 层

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

### 3.1 build_integrated_samples.py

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

### 3.2 validate_integrated_samples.py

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

### 3.3 run_object_assets_all.sh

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

### 3.4 run_sharpa_retarget_all.sh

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

### 3.5 run_sharpa_train_eval_all.sh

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

## 4. 第一版最小闭环：抓面包单任务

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

### 4.1 检查 HaMeR hand pkl 是否存在

```bash
ls -lh "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_hand.pkl"
ls -lh "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_obj.pkl"
ls -la "${ROOT}/data/HO-Tracker/data/test_sample/${DATA_TYPE}/hamer_${METHOD}_${SESSION}@0/${SIDE}_urdf"
```

如果不存在，先回到 HaMeR 手部手册运行 pkl export。

### 4.2 生成或检查 object asset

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

### 4.3 构建 integrated sample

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

### 4.4 验证 integrated sample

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

### 4.5 Sharpa retarget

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

### 4.6 Sharpa short train / rollout / score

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

## 5. h1o1 全量执行顺序

第一版建议只做 h1o1 单手任务，把 pipeline 接通后再扩展 h2o2。

### 5.1 确认所有 hand pkl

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

### 5.2 批量生成 object asset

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

### 5.3 批量构建 integrated sample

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

### 5.4 批量 retarget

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

### 5.5 批量训练评测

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

## 6. h2o2 双手任务处理建议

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

## 7. 推荐实现优先级

### 第一优先级：单任务最小闭环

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

### 第二优先级：h1o1 全量

```text
pipeline_enhanced_<session>@0
```

先跑 enhanced，全量通了以后再补：

```text
pipeline_baseline_<session>@0
pipeline_multiview_<session>@0
```

### 第三优先级：方法对比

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

### 第四优先级：h2o2

等 h1o1 跑通后再做双手任务。

## 8. 常见问题

### 8.1 为什么不能直接复制 third_part 的 URDF 目录？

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

### 8.2 为什么 object trajectory 第一版用 pose_3d.hdf5？

因为 Sharpa tracking 的第一目标是先把 pipeline 接通，object trajectory 使用 GT 可以减少变量。物体 3D 重建的 mesh 先负责 IsaacGym asset 化，trajectory 后续再替换为物体模块估计值做对比。

### 8.3 enhanced 和 multiview 该选哪个？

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

### 8.4 retarget 成功但 train 失败怎么办？

优先检查：

```text
1. <side>_urdf/scan.urdf 是否能被 IsaacGym load。
2. scan.urdf 是否引用 scan.obj 和 collision/collision.obj。
3. object mesh 尺度是否是米制。
4. retarget opt.pkl 是否存在。
5. train 的 side 是否和 sample side 一致。
```

### 8.5 eval_score 找不到结果怎么办？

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

## 9. 最终交付物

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

## 10. 当前建议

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

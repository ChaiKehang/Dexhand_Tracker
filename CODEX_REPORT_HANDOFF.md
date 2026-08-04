# Codex Report Handoff：Sharpa / Inspire 灵巧手轨迹追踪课程项目

> 本文件面向后续接手仓库、但无法访问原 AutoDL 会话的 Codex agent。请先完整
> 阅读本文件，再阅读 `README.md`、`artifacts/MANIFEST.md` 和本文列出的源码。
> 最终 AAAI 报告已经生成在 `report/course_project_report.tex` 和
> `report/course_project_report.pdf`（3 页）。后续 agent 应先复核现有报告，
> 不要退回早期的单轨迹结论。

## 0. 给后续 Codex 的直接任务

请把本项目理解为一个强化学习课程项目，而不是单纯的工程复现：

1. 实际问题是：在 Isaac Gym 中，让机械灵巧手和物体跟踪来自 HO-Tracker
   人手演示的时序轨迹。
2. 我们从头完成了 Sharpa Hand 的 URDF、运动学映射和 MANO-to-Sharpa
   remapping 配置，得到可用于 PPO 训练的 Sharpa V2 参考轨迹。
3. 我们跑通了 Inspire 和 Sharpa 两种灵巧手的 PPO baseline。
4. 在 baseline 上实现了阶段 B：**阶段感知的接触与物体保持奖励**
   （phase-aware contact and object-retention reward）。
5. 针对两种形态不同的灵巧手分别调整了阶段 B 的四个奖励权重，而不是强迫
   两种手共享一组权重。
6. `0f900@0` 保留四组既有正式实验；其余 9 条左手轨迹各自完成
   `2 hands × 2 methods`，共新增 36 个从零训练 100-epoch 模型。
7. 40 个模型均使用自己的轨迹和 epoch-100 checkpoint 做 512-rollout；最终
   20 个 baseline--Stage B 对照为 `8 win / 10 tie / 2 loss`，未达到预设
   `15/20` 门槛。
8. 按预设 fallback，报告详细展示两种手都严格改善的三条轨迹：
   `0f900@0`、`1c03f@12`、`bbefc@6`。

报告的核心研究问题应写成：

> 原始模仿奖励中的指尖力项只鼓励增大接触力，没有区分参考演示中“应当接触”
> 和“不应接触”的阶段。阶段感知奖励能否通过匹配参考接触时序、在抓取阶段
> 加强物体保持并惩罚过大接触力，提高灵巧手轨迹追踪的成功率？

不要把已经放弃的参考残差动作方案写进最终方法。最终仓库中没有阶段 A 的
实现，正式结果也不包含阶段 A。

---

## 1. 项目任务与数据范围

### 1.1 实际任务

输入是一段人手操作物体的 HO-Tracker 演示。演示提供：

- MANO/人手腕部位置与旋转；
- 人手关节点随时间变化的轨迹；
- 物体位置与旋转轨迹；
- 物体 URDF 和几何 Mesh；
- 手指到物体的参考距离等派生量。

系统需要完成两步：

1. **运动重定向（remapping/retargeting）**：将 MANO 人手轨迹转换为具体
   机械灵巧手的腕部姿态与关节角参考轨迹。
2. **物理轨迹追踪**：PPO policy 在 Isaac Gym 物理仿真中输出腕部控制和
   手指关节目标，使机械手与物体尽量跟随参考演示并完成整段序列。

### 1.2 最终实验范围

正式实验使用 HO-Tracker `test_sample/h1o1` 的全部 10 条左手轨迹：

```text
07301@1, 0f900@0, 1c03f@12, 2ddc8@2, 39e5e@5,
81a95@5, ab61c@6, bbefc@6, c1b07@6, ebf46@1
```

原始数据位于：

```text
data/HO-Tracker/data/test_sample/h1o1/<trajectory>/
```

关键文件包括：

```text
left_hand.pkl
left_obj.pkl
left_urdf/scan.urdf
left_urdf/scan.ply
```

这是多轨迹、单随机种子实验：每条轨迹单独训练 policy，不是用
`0f900@0` checkpoint 做跨轨迹零样本评测。9 条新增轨迹的 rollout 使用
`min_episode_length=1`；按用户要求不重跑的 `0f900@0` 保留原正式配置
`min_episode_length=20`。每条轨迹内部 baseline/Stage B 条件一致，但报告应
标明该跨批次协议差异。

---

## 2. 环境与工程基础

已经验证的运行环境：

```text
AutoDL
Ubuntu/Linux
NVIDIA RTX 4090
Python 3.8.20
PyTorch 1.13.1+cu117
torchvision 0.14.1+cu117
Isaac Gym Preview 4
NumPy 1.23.5
```

Conda 环境位置：

```text
/root/autodl-tmp/envs/maniptrans
```

每个新终端的典型初始化：

```bash
source /root/autodl-tmp/miniforge3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/maniptrans
cd /root/autodl-tmp/PIteam/HO-Tracker-Baseline-Challenge
export PYTHONPATH=.:${PYTHONPATH:-}
```

完整安装步骤见 `README.md`。环境、Isaac Gym GPU PhysX、VNC 可视化和
rollout 保存流程都已经验证。VNC 属于调试与展示工具，不是报告中的算法贡献。

---

## 3. 从头配置 Sharpa Hand 支持

这一部分请在报告中描述为完整的 Sharpa 集成与 remapping 配置，不需要讨论
任何其他历史版本。

### 3.1 Sharpa URDF 与 DexHand 接口

核心实现：

```text
maniptrans_envs/lib/envs/dexhands/sharpa.py
maniptrans_envs/assets/sharpa_wave/left_sharpa_wave/
maniptrans_envs/assets/sharpa_wave/right_sharpa_wave/
```

`Sharpa` 类完成了：

- 左右手 URDF 路径注册；
- 33 个用于运动学/追踪的 rigid-body link 定义；
- 22 个可控关节自由度（DOF）定义；
- MANO 语义关节到 Sharpa link 的一对多映射；
- 五个接触部位定义；
- 指尖和分层关节在 tracking reward/evaluation 中的索引；
- 左右手各自的坐标系旋转；
- DexHandFactory 中的 `sharpa_lh` / `sharpa_rh` 注册。

Sharpa 的 22 个 DOF 为：

```text
index:  MCP FE, MCP AA, PIP, DIP
middle: MCP FE, MCP AA, PIP, DIP
pinky:  CMC, MCP FE, MCP AA, PIP, DIP
ring:   MCP FE, MCP AA, PIP, DIP
thumb:  CMC FE, CMC AA, MCP FE, MCP AA, IP
```

五个接触 link：

```text
thumb_elastomer
index_elastomer
middle_elastomer
ring_elastomer
pinky_elastomer
```

这使 PPO 环境、reward、contact force 读取和评测代码可以通过统一的
`DexHand` 接口同时支持 Inspire 与 Sharpa。

### 3.2 MANO 到 Sharpa 的运动学映射

核心脚本：

```text
main/dataset/mano2dexhand.py
main/dataset/ho_tracker.py
```

输入包括：

- MANO wrist position；
- MANO wrist axis-angle rotation；
- MANO semantic joint positions；
- object trajectory；
- Sharpa URDF joint limits 和 forward kinematics chain。

输出为：

```text
data/retargeting/HO-Tracker/
  mano2sharpa_lh_v2/test_sample/h1o1/0f900@0/opt.pkl
```

`opt.pkl` 包含：

```text
opt_wrist_pos    # 每帧机械手腕部位置
opt_wrist_rot    # 每帧机械手腕部 axis-angle 旋转
opt_dof_pos      # 每帧 22 维 Sharpa 关节角
opt_joints_pos   # Isaac Gym 中各追踪 link 的三维位置
```

### 3.3 坐标系标定

HO-Tracker/MANO 与 Sharpa URDF 的掌心坐标轴不同。Sharpa LH 使用版本化的
V2 掌心旋转：

\[
R_{\mathrm{v2}} =
\begin{bmatrix}
0 & 0 & 1\\
-1 & 0 & 0\\
0 & -1 & 0
\end{bmatrix}.
\]

该旋转由 24 个轴对齐、右手系候选坐标约定中进行标定，依据是在
`0f900@0` 参考序列上最小化固定腕部条件下 MANO-to-Sharpa link 的拟合误差。

`main/dataset/ho_tracker.py` 根据：

```text
retargetVariant=v2
```

选择 `relative_rotation_v2`。输出目录使用 `_v2` 后缀，使参考轨迹版本与
训练 checkpoint 保持明确对应关系。

### 3.4 安全的关节优化

Sharpa remapping 启用了：

```text
--safe_retarget
--lock_wrist
--output_suffix _v2
--retarget_variant v2
```

具体作用：

- `safe_retarget`：每个关节从其自身 URDF 合法范围内部初始化；每次 Adam
  更新后直接投影优化参数本身，而不只在 forward 时临时 clamp。这样处于边界
  的关节仍能在后续迭代获得有效梯度。
- `lock_wrist`：腕部位置和旋转直接使用 HO-Tracker 参考，不把腕部漂移当成
  降低手指拟合误差的自由变量；优化集中在 22 个 Sharpa 手指关节。
- `output_suffix _v2`：将结果保存到独立且可追踪的 V2 路径。
- `retarget_variant v2`：使用标定后的 Sharpa LH 掌心坐标变换。

### 3.5 Remapping 优化目标

令 \(q_t\) 为第 \(t\) 帧 Sharpa 的 22 维关节角，
\(p_j^{S}(q_t)\) 为 Sharpa forward kinematics 得到的第 \(j\) 个 link
位置，\(p_j^{H}\) 为对应 MANO 目标位置，则主要目标为：

\[
\mathcal{L}_{\mathrm{track}}
=
\frac{1}{N}
\sum_j w_j
\left\|
p_j^{S}(q_t)-p_j^{H}
\right\|_2.
\]

指尖使用更大的权重：

```text
thumb tip: 25
index tip: 20
middle tip: 10
ring tip: 7
pinky tip: 5
other links: 1
```

代码也支持腕部位置和旋转损失：

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{track}}
+\lambda_p\mathcal{L}_{\mathrm{wrist-pos}}
+\lambda_R\mathcal{L}_{\mathrm{wrist-rot}},
\]

但正式 Sharpa V2 使用 `lock_wrist`，腕部不参与 Adam 更新。

优化器为 Adam，关节默认学习率为 `0.0004`；正式命令最多运行 7000 次
迭代，并每 100 次检查一次收敛。

### 3.6 Sharpa V2 正式生成命令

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

后续所有 Sharpa 训练和评测必须同时传递：

```text
retargetSuffix=_v2
retargetVariant=v2
```

否则会加载错误的参考轨迹版本。

---

## 4. PPO baseline 的 MDP 与运行逻辑

### 4.1 MDP 表述

可以把问题写成有限时域 MDP：

\[
\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma,T).
\]

- 状态/观测 \(\mathcal{S}\)：当前机械手 proprioception、物体和接触状态、
  下一帧参考手/物轨迹。
- 动作 \(\mathcal{A}\)：腕部力、腕部力矩以及所有手指关节的位置目标。
- 转移 \(P\)：Isaac Gym PhysX 在 \(1/60\) 秒仿真步长下推进手、物体和接触。
- 奖励 \(r\)：手腕、关节、指尖、物体位姿和速度跟踪奖励，加能量/接触项。
- 折扣因子：\(\gamma=0.99\)。
- 时域 \(T\)：参考演示长度，环境最大 `episodeLength=1200`。

### 4.2 Observation

环境构造三个 observation group，随后由 `SimpleFeatureFusion` 拼接并编码。

#### Proprioception

```text
q             当前关节角
cos(q)
sin(q)
base_state    腕部位置、四元数、线速度和角速度，共 13 维
```

维度：

\[
D_{\mathrm{prop}} = 13 + 3n_q.
\]

因此：

```text
Inspire: nq=12 -> 49 dimensions
Sharpa:  nq=22 -> 79 dimensions
```

#### Privileged/current physical state

包括：

```text
joint velocity dq
object position/quaternion/linear velocity/angular velocity
five fingertip contact forces（每指 xyz + magnitude）
object center of mass
object weight
```

维度：

\[
D_{\mathrm{priv}}=n_q+37.
\]

因此：

```text
Inspire: 49 dimensions
Sharpa:  59 dimensions
```

虽然键名叫 `privileged`，当前网络通过同一个 `SimpleFeatureFusion` 将它与
proprioception、target 一起输入共享 actor-critic。

#### Next-target observation

正式配置：

```text
obsFutureLength=1
```

即 policy 每步看到下一帧参考，包括：

- wrist position/velocity/rotation/angular velocity 及相对误差；
- MANO joint position/velocity 及相对误差；
- object position/velocity/rotation/angular velocity 及相对误差；
- object-to-joint distances；
- reference fingertip distances；
- 128 维 object BPS descriptor。

其维度为：

\[
D_{\mathrm{target}}=170+10n_b,
\]

其中 \(n_b\) 是用于追踪的 hand body 数：

```text
Inspire: nb=18 -> 350 dimensions
Sharpa:  nb=33 -> 500 dimensions
```

总输入维度：

```text
Inspire: 49 + 49 + 350 = 448
Sharpa:  79 + 59 + 500 = 638
```

### 4.3 Action

正式实验不使用 wrist PID，因此动作格式为：

\[
a_t=
\left[
f_x,f_y,f_z,\tau_x,\tau_y,\tau_z,
\hat q_1,\ldots,\hat q_{n_q}
\right].
\]

- 前 3 维：归一化腕部力；
- 接下来 3 维：归一化腕部力矩；
- 后 \(n_q\) 维：归一化到 \([-1,1]\) 的关节位置目标。

动作维度：

```text
Inspire: 6 + 12 = 18
Sharpa:  6 + 22 = 28
```

关节动作被缩放到各关节的 URDF 上下限。所有动作经过：

```text
actionsMovingAverage=0.4
```

的平滑，再送入 PhysX position target / rigid-body force 接口。

### 4.4 PPO 网络与训练参数

网络结构：

1. 三组 observation 直接拼接；
2. 3 层、每层 512 hidden units 的 Swish feature encoder；
3. 输出 256 维融合特征；
4. actor-critic 共享 MLP：`[256, 512, 128, 64]`，ELU；
5. 连续动作均值由线性层输出；
6. 使用可学习但与状态无关的 fixed action standard deviation；
7. value head 与 actor 共享主体网络。

主要 PPO 参数：

```text
gamma=0.99
GAE lambda/tau=0.95
clip epsilon=0.2
learning_rate=2e-4
horizon_length=32
minibatch_size=1024
mini_epochs=5
critic_coef=4
entropy_coef=0
grad_norm=1
KL threshold=0.008
```

所有正式实验使用：

```text
num_envs=4096
seed=42
max_iterations=100
checkpoint=''
from_ckpt_epoch=false
randomStateInit=true
rolloutStateInit=false
```

因此四组 policy 都是随机初始化后单次连续训练 100 epoch，不存在从其他
checkpoint 续训或额外 fine-tune。

---

## 5. 原始 baseline reward 的问题

原始 imitation reward 已包含：

- wrist position/rotation/velocity tracking；
- fingertip 和分层关节 position tracking；
- object position/rotation/velocity tracking；
- joint velocity tracking；
- power 和 wrist power 项；
- fingertip force 项。

物体位置和旋转基础奖励分别为：

\[
r_{\mathrm{obj-pos}}=\exp(-80\|p_o-p_o^*\|_2),
\]

\[
r_{\mathrm{obj-rot}}=\exp(-3|\Delta\theta_o|).
\]

原始指尖力奖励近似为：

\[
r_{\mathrm{force}}^{\mathrm{old}}
=
\exp\left(
-\frac{1}{\sum_i \|\tilde F_i\|_2+\epsilon}
\right),
\]

其中 \(\tilde F_i\) 是根据参考指尖距离进行 mask 后的接触力。

这个函数随总接触力增大而增大。它不能明确表达：

- 当前参考帧是否本来就应该接触；
- 实际接触是否与参考接触阶段一致；
- 抓住物体后是否应增加物体保持；
- 接触力是否已经过大。

这就是阶段 B 的直接动机。

---

## 6. 阶段 B：阶段感知接触与物体保持奖励

### 6.1 不变的部分

阶段 B 不改变：

- remapping 参考轨迹；
- observation space；
- action space；
- PPO 网络；
- PPO loss；
- episode success/failure 判定；
- 训练预算。

它只改变 reward 中的接触部分，因此 baseline 与阶段 B 构成清晰的单因素
对照。配置默认：

```text
task.env.phaseAwareReward.enabled=false
```

关闭时执行原始 baseline。

### 6.2 参考接触概率

对于五个指尖中的第 \(i\) 个，设参考轨迹中指尖到物体的距离为 \(d_i^*\)：

\[
c_i^{\mathrm{ref}}
=
\sigma\left(
\frac{d_{\mathrm{ref}}-d_i^*}{\tau_d}
\right).
\]

固定参数：

```text
d_ref = referenceContactDistance = 0.025 m
tau_d = referenceDistanceTemperature = 0.003 m
```

距离显著小于 2.5 cm 时参考接触概率接近 1；距离较远时接近 0。

### 6.3 仿真实际接触概率

设仿真中的指尖接触力模长为：

\[
F_i=\|\mathbf{F}_i\|_2,
\]

则：

\[
c_i^{\mathrm{sim}}
=
\sigma\left(
\frac{F_i-F_{\mathrm{th}}}{\tau_F}
\right),
\]

其中：

```text
F_th = contactForceThreshold = 0.5 N
tau_F = contactForceTemperature = 0.25 N
```

### 6.4 接触一致性

\[
C
=
1-\frac{1}{5}
\sum_{i=1}^{5}
\left|
c_i^{\mathrm{sim}}-c_i^{\mathrm{ref}}
\right|.
\]

如果参考演示要求接触且仿真确实接触，或者参考演示不要求接触且仿真没有
接触，\(C\) 都会较高。因此它不是简单奖励“力越大越好”，而是奖励接触
时序一致。

### 6.5 抓取阶段门控

\[
g
=
\sigma\left(
\frac{\sum_i c_i^{\mathrm{ref}}-N_{\min}}{\tau_g}
\right),
\]

其中：

```text
N_min = minimumReferenceContacts = 1.5
tau_g = phaseTemperature = 0.25
```

当参考轨迹中大约至少两个指尖进入接触时，\(g\) 接近 1，表示当前处于抓取/
保持阶段。未进入抓取阶段时，额外的物体保持奖励被抑制。

### 6.6 物体位置和旋转保持

\[
r_{\mathrm{hold-pos}}
=w_p g r_{\mathrm{obj-pos}},
\]

\[
r_{\mathrm{hold-rot}}
=w_R g r_{\mathrm{obj-rot}}.
\]

注意这里复用了 baseline 中已经归一化到 \((0,1]\) 的 object tracking
reward，而不是直接把米或角度误差加进 reward。

### 6.7 过大接触力惩罚

\[
P_F
=
w_F\frac{1}{5}
\sum_{i=1}^{5}
\left[
\max\left(
\frac{F_i-F_{\max}}{F_{\max}},0
\right)
\right]^2,
\]

其中：

```text
F_max = maxContactForce = 10 N
```

只有超过 10 N 的部分才被二次惩罚。

### 6.8 最终阶段 B reward

令 \(r_{\mathrm{base}}\) 为原始总奖励，其中已经包含
\(r_{\mathrm{force}}^{\mathrm{old}}\)。阶段 B 使用：

\[
\boxed{
r_B
=r_{\mathrm{base}}
-r_{\mathrm{force}}^{\mathrm{old}}
+w_C C
+w_p g r_{\mathrm{obj-pos}}
+w_R g r_{\mathrm{obj-rot}}
-P_F
}
\]

也就是：

1. 删除原始单调增大的指尖力项；
2. 加入参考/实际接触一致性；
3. 只在抓取阶段额外加强物体位置与旋转保持；
4. 惩罚超过安全阈值的接触力。

### 6.9 代码位置

```text
main/cfg/task/ResDexHand.yaml
  phaseAwareReward 参数接口

maniptrans_envs/lib/envs/tasks/dexhandmanip_sh.py
  配置读取和参数检查
  compute_reward() 中替换原 force reward
  compute_phase_aware_contact_reward()
```

为了方便 TensorBoard/日志分析，还记录：

```text
reward_original_finger_tip_force
reward_phase_contact
reward_phase_object_hold
reward_phase_object_rotation_hold
reward_phase_force_penalty
phase_grasp
tip_force_mean
```

---

## 7. 为什么两种灵巧手使用不同超参数

两种手的形态和动作空间不同：

| 属性 | Inspire | Sharpa |
|---|---:|---:|
| DOF | 12 | 22 |
| Tracking bodies | 18 | 33 |
| Action dimension | 18 | 28 |
| Total observation dimension | 448 | 638 |
| Baseline success | 96.6797% | 89.2578% |

Inspire baseline 已经很稳定，因此最佳 I3 更强调“接触是否与参考一致”，额外
物体保持权重适中：

```text
I3:
contactWeight=2.0
objectHoldWeight=2.0
objectRotationHoldWeight=0.5
forcePenaltyWeight=0.5
```

Sharpa 具有更多关节、更高维动作以及更复杂的接触动力学，baseline 更容易在
抓取过程中丢失物体。最佳 B2 因而使用更强的抓取阶段物体保持：

```text
B2:
contactWeight=1.0
objectHoldWeight=4.0
objectRotationHoldWeight=1.0
forcePenaltyWeight=0.5
```

这不是改变 PPO 算法或给 Sharpa 更多训练预算，而是在同一阶段 B reward
结构中为不同 morphology 选择不同权重。

---

## 8. 四组正式训练与评测

### 8.1 公平性协议

四组实验都满足：

```text
从随机网络初始化
单次连续训练 100 epoch
不加载 checkpoint
num_envs=4096
learning_rate=2e-4
seed=42
actionsMovingAverage=0.4
同一序列 0f900@0
epoch-100 checkpoint
512-rollout evaluation
```

训练使用：

```text
randomStateInit=true
rolloutStateInit=false
```

正式 rollout 使用：

```text
test=true
randomStateInit=false
rolloutStateInit=false
num_rollouts_to_save=512
save_successful_rollouts_only=false
```

因此失败轨迹也进入成功率分母。

### 8.2 结果

| Hand | Method | Success | Success rate | et (cm) | er (°) | ej (cm) | eft (cm) |
|---|---|---:|---:|---:|---:|---:|---:|
| Inspire | Baseline | 495/512 | 96.6797% | 0.222 | 8.495 | 1.665 | 1.338 |
| Inspire | Stage B I3 | **507/512** | **99.0234%** | 0.222 | 8.856 | 1.711 | 1.493 |
| Sharpa | V2 Baseline | 457/512 | 89.2578% | 0.339 | 10.247 | 2.156 | **1.400** |
| Sharpa | Stage B B2 | **506/512** | **98.8281%** | **0.286** | **8.009** | **2.135** | 1.438 |

指标定义：

- success rate：完成参考序列且未触发失败条件的 rollout 比例；
- \(e_t\)：成功 rollout 中物体平均平移误差；
- \(e_r\)：成功 rollout 中物体平均旋转误差；
- \(e_j\)：成功 rollout 中全部追踪关节平均位置误差；
- \(e_{ft}\)：成功 rollout 中五个指尖平均位置误差。

**重要：四个误差指标只在 successful rollouts 上求平均；成功率使用完整
512 条轨迹。** 因此不能把误差和成功率当成相同样本集合上的单一指标。

### 8.3 Inspire 结果解释

I3 相比 baseline：

```text
success: 495 -> 507，增加 12 条
success rate: +2.34375 percentage points
et: 基本相同
er、ej、eft: 略有增加
```

因此正确结论是：

> I3 提高了 Inspire 完成整段序列的鲁棒性，但没有同时改善全部成功轨迹上的
> 精度指标，体现了成功率和条件跟踪误差之间的权衡。

不要写成“I3 在所有指标上都优于 baseline”。

### 8.4 Sharpa 结果解释

B2 相比 V2 baseline：

```text
success: 457 -> 506，增加 49 条
failure: 55 -> 6
success rate: +9.5703125 percentage points
et: 0.339 -> 0.286 cm
er: 10.247 -> 8.009 degree
ej: 2.156 -> 2.135 cm
eft: 1.400 -> 1.438 cm
```

正确结论是：

> B2 显著提高 Sharpa 的序列完成率，并改善物体平移、旋转和整体关节误差；
> 指尖误差略有增加。这支持“阶段感知接触与物体保持对高自由度 Sharpa 的
> 物理稳定性尤其重要”的解释。

### 8.5 评测成功/失败阈值

评测模式中，运行至少 8 步后，如果出现以下任一条件则 episode 失败：

```text
object translation error > 3 cm
object rotation error > 30 degree
any fingertip tracking error > 6 cm
level-1 joint error > 8 cm
level-2 joint error > 8 cm
或速度/角速度数值异常
```

到达参考轨迹末端且未失败则成功。

---

## 9. 精选证据与文件索引

### 9.1 首先阅读

```text
README.md
BASELINE_PIPELINE.md
artifacts/MANIFEST.md
```

### 9.2 Remapping 和手模型

```text
maniptrans_envs/lib/envs/dexhands/sharpa.py
main/dataset/mano2dexhand.py
main/dataset/ho_tracker.py
maniptrans_envs/assets/sharpa_wave/
```

### 9.3 PPO 与环境

```text
main/cfg/task/ResDexHand.yaml
main/cfg/rl_train/ResDexHandPPO.yaml
maniptrans_envs/lib/envs/tasks/dexhandmanip_sh.py
lib/rl/network_builder_residual_sh.py
lib/nn/features/fusion.py
```

`network_builder_residual_sh.py` 是项目原始 `ResDexHand` baseline 网络文件名，
不是最终报告中的阶段 A 方法。

### 9.4 四组可提交 artifact

```text
artifacts/inspire/baseline/
artifacts/inspire/stage_b_i3/
artifacts/sharpa/baseline_v2/
artifacts/sharpa/stage_b_b2/
```

每组包含：

```text
checkpoint_epoch100.pth
train_config.yaml
eval_config.yaml
eval.json
train.log
rollout.log
eval.log
```

Sharpa baseline 还包含 `retarget.log`。

原始 `rollouts.hdf5` 每个约 1--1.8 GB，没有提交 Git。报告数值以
`artifacts/*/*/eval.json`、文本日志和 `MANIFEST.md` 为准。

### 9.5 归档配置中的 residual 字段

Sharpa V2 baseline 的原始训练配置和日志中存在：

```text
referenceResidual: false
residualScale: 0.35
```

这是训练时保存的完整配置快照。`referenceResidual=false` 表明该功能未启用；
`residualScale` 在该实验中不生效。不要据此声称 baseline 使用了残差动作，
也不要把它写成正式方法。

---

## 10. 已完成的 4 页内 AAAI 报告结构

当前报告位于 `report/course_project_report.tex`，已用 `aaai2026.sty` 编译为
3 页 PDF。以下内容用于复核或后续修改，不应重新套用早期单轨迹叙述。

### 标题建议

英文：

> Phase-Aware Contact Reward Shaping for Dexterous Hand-Object Trajectory Tracking

或更强调 Sharpa：

> Improving Sharpa Hand-Object Tracking with Phase-Aware Contact and Object-Retention Rewards

### Abstract

用约 120--160 词完成：

1. 问题：人手演示到机械灵巧手的物理轨迹追踪；
2. 工程基础：完成 Sharpa remapping 和 PPO baseline；
3. 方法：阶段感知接触、抓取门控、物体保持和过力惩罚；
4. 实验：Inspire/Sharpa、baseline/Stage B、相同 100-epoch 预算；
5. 完整筛选：20 个对照为 `8 win / 10 tie / 2 loss`，未达到 15-win 门槛；
6. fallback 结果表：只列两种手都改善的 `0f900@0`、`1c03f@12`、
   `bbefc@6`；
7. 限制：单 seed、逐轨迹训练、hand-specific 权重，以及按完整筛选结果选择
   报告子集。

### 1. Introduction / Background

建议内容：

- 人手与机械手在形态、DOF 和动力学上的差异；
- 几何 remapping 只能提供 kinematic reference，不能保证物理接触中稳定；
- PPO 需要补偿接触、物体惯性和跟踪误差；
- 原始指尖力奖励缺少接触阶段语义；
- 贡献列表：
  1. Sharpa V2 MANO remapping；
  2. 阶段感知接触 reward；
  3. hand-specific reward weights；
  4. 10 条轨迹、40 个独立模型的公平成对评测。

### 2. Method

建议拆成：

1. Task and MDP；
2. MANO-to-Sharpa remapping；
3. PPO baseline；
4. Phase-aware reward。

报告篇幅有限，MDP observation 不必列出每一个 tensor，但应给出：

```text
Sharpa 638-D observation, 28-D action
Inspire 448-D observation, 18-D action
```

阶段 B 建议保留一个完整 boxed reward 公式，并用一张小图或文字流程表示：

```text
reference fingertip distance -> desired-contact probability
simulated fingertip force -> actual-contact probability
desired vs actual -> contact consistency
reference contacts -> grasp-phase gate
gate × object tracking reward -> retention
excess force -> penalty
```

### 3. Experiments

当前报告已经写清：

- 10 条 h1o1 left-hand sequence；
- left hand；
- RTX 4090 / Isaac Gym；
- 4096 parallel environments；
- seed 42；
- from-scratch 100 epochs；
- epoch-100 checkpoint；
- 512 rollout；
- success 和四种误差指标；
- 20 个对照的 8/10/2 完整筛选结论；
- 结果表为何只选择三条双手都改善的轨迹。

主表按 fallback 放 3 条轨迹的 6 个 baseline--Stage B 结果。奖励权重为：

```text
Inspire weights: (2, 2, 0.5, 0.5)
Sharpa weights:  (1, 4, 1, 0.5)
```

不要在主报告中展开已经删除的 I1/I2/I4、B1/B3 实验，因为它们不是最终保留
证据，也会挤占 4 页篇幅。

### 4. Conclusion and Limitations

结论应包含：

- 阶段感知接触 reward 在不改变 PPO 网络和训练预算的情况下，对部分轨迹
  提高成功率；
- 三条双手改善轨迹给出 reward 有效的正向案例，但 8/20 说明它不是稳定的
  通用替代；
- 成功率和成功轨迹误差并不总同步改善；
- 使用 10 条轨迹但只验证一个 seed，且每条轨迹单独训练；
- 后续需要 trajectory-conditioned policy、多 seed、权重敏感性和接触力统计。

### References

后续 Codex 应自行联网核对并引用原始/权威来源，不要凭记忆伪造条目。至少考虑：

- PPO 原论文；
- Isaac Gym 官方论文/技术资料；
- ManipTrans 或本仓库对应方法来源；
- HO-Tracker 数据/方法来源；
- 若报告中讨论 dexterous imitation/contact reward，再引用直接相关论文。

---

## 11. 报告中必须避免的错误

1. 不要说实验覆盖了完整 HO-Tracker 数据集。
2. 不要说做了多 seed 实验。
3. 不要说阶段 B 修改了 PPO loss、网络、observation 或 action。
4. 不要说 Stage B 在 Inspire 的全部误差指标上都更好。
5. 不要把训练日志中的 `sr` 当成正式 512-rollout success rate。
6. 不要把 `reward` 数值直接解释成厘米、角度或成功率。
7. 不要把只在 successful rollouts 上统计的误差当成全部 rollout 的均值。
8. 不要把 Sharpa baseline 归档配置中的 `referenceResidual=false` 写成启用了
   残差动作。
9. 不要声称 B2 的 98.8281% 已证明跨任务泛化。
10. 不要虚构没有保存的 ablation、视频、置信区间或显著性检验。
11. 不要把新增 9 条轨迹写成 `0f900@0` checkpoint 的零样本评测；它们各自
    重新训练了四个模型。
12. 不要说 Stage B 在 10 条轨迹上稳定更好；完整结论是 8 win、10 tie、
    2 loss。
13. 不要隐藏结果表的三条轨迹来自“两个手都严格改善”的 fallback 筛选规则。
14. 不要忽略 `0f900@0` 的 `min_episode_length=20` 与新增轨迹的 `=1` 差异。

---

## 12. 后续 Codex 的工作清单

在复核或修改报告前：

- [ ] 完整阅读本文件。
- [ ] 阅读 `README.md` 的运行命令。
- [ ] 阅读 `artifacts/MANIFEST.md`。
- [ ] 运行 `scripts/verify_all_lh_from_scratch.py`，确认 40 组结果审计通过。
- [ ] 核对 `outputs/all_lh_from_scratch/summary.json` 与 `comparisons.md`。
- [ ] 核对阶段 B reward 源码和 YAML。
- [ ] 核对 Sharpa remapping 源码。
- [ ] 只从权威来源补充文献。

在输出报告时：

- [ ] 使用 AAAI 模板。
- [ ] 全文不超过 4 页，包含参考文献。
- [ ] 给出 MDP。
- [ ] 给出阶段 B 核心公式。
- [ ] 给出三条 fallback 轨迹的 6 个成对结果，并说明完整 8/10/2 筛选。
- [ ] 区分成功率和成功轨迹条件误差。
- [ ] 明确多轨迹、单 seed、逐轨迹训练和评测协议差异。
- [ ] 不加入未验证结果。

如果 Git 仓库中缺少原始 HDF5 rollout，不要重新猜测数值；使用
`outputs/all_lh_from_scratch/summary.json`、`comparisons.csv`、归档的四个
`eval.json` 和审计脚本中已经核验的结果。

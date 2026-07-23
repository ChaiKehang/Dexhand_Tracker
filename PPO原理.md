可以。下面不再从中间某几个张量讲，而是从“强化学习在解决什么问题”开始，把 PPO 一轮训练从头到尾串起来，并始终对应你的 Sharpa 灵巧手环境。

先固定符号：

```text
B = 4096       并行环境数量
H = rollout 长度
A = 28         动作维度
N = B × H      一轮收集的 transition 总数
```

一次完整 PPO 训练循环是：

```text
用当前策略收集 H 步数据
        ↓
计算每个动作的 Advantage
        ↓
用 PPO Loss 更新 Actor 和 Critic 多个 mini-batch
        ↓
丢弃这批旧数据
        ↓
用更新后的策略重新收集数据
```

# 一、PPO 要解决什么问题

强化学习环境在每个时刻 $t$ 提供当前状态：

$$
s_t
$$

策略根据状态选择动作：

$$
a_t\sim\pi_\theta(a_t\mid s_t)
$$

环境执行动作后，返回：

$$
s_{t+1},\quad r_t,\quad d_t
$$

其中：

* $s_{t+1}$：下一状态；
* $r_t$：奖励；
* $d_t$：这一回合是否结束。

在灵巧手任务中，可以理解为：

```text
s_t：
当前关节角、手腕状态、物体状态、目标轨迹等

a_t：
根部控制 6 维 + 22 个关节控制，共 28 维

r_t：
手部、物体、接触状态跟踪得有多好

s_{t+1}：
IsaacGym 前进一步后的新状态
```

强化学习的目标不是让当前一步奖励最大，而是让长期累计奖励最大：

$$
G_t
=

r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
$$

其中 $\gamma\in[0,1]$ 是折扣因子。

PPO 最终要优化的是：

$$
J(\theta)
=

\mathbb E_{\pi_\theta}
\left[
\sum_{t=0}^{\infty}\gamma^t r_t
\right]
$$

也就是让策略网络学会输出能带来较高长期回报的动作。

---

# 二、PPO 中有两个网络

PPO 通常采用 Actor–Critic 结构。

## 1. Actor：决定做什么

Actor 表示策略：

$$
\pi_\theta(a_t\mid s_t)
$$

输入当前观测，输出动作概率分布。

在连续控制中，Actor 通常输出高斯分布参数：

$$
\mu_\theta(s_t),\qquad \sigma_\theta(s_t)
$$

于是策略是：

$$
\pi_\theta(a_t\mid s_t)
=

\mathcal N
\left(
\mu_\theta(s_t),
\operatorname{diag}(\sigma_\theta^2(s_t))
\right)
$$

对于你的 4096 个环境：

```text
mu    [4096,28]
sigma [4096,28]
```

然后采样：

$$
a_t
=

\mu_\theta(s_t)
+
\sigma_\theta(s_t)\odot\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

得到：

```text
action [4096,28]
```

Actor 的职责是：

> 在当前状态下，给出一个动作分布，并从中选择要执行的动作。

## 2. Critic：判断当前状态有多好

Critic 输出状态价值：

$$
V_\phi(s_t)
$$

它表示：

> 从当前状态开始，继续按照当前策略行动，未来预计能获得多少累计折扣奖励。

对于 4096 个环境：

```text
value [4096,1]
```

Critic 不控制机器人，只负责评价状态。

---

# 三、第一步：环境 Reset

训练开始时，4096 个环境分别初始化。

例如使用 Reference State Initialization 时：

```text
环境 0 从参考轨迹第 12 帧开始
环境 1 从参考轨迹第 85 帧开始
环境 2 从参考轨迹第 143 帧开始
……
```

每个环境获得初始观测：

$$
o_0
$$

你的环境可能把观测分成：

```text
proprioception [4096,79]
target          [4096,500]
privileged      [4096,59]
```

Actor 通常看到：

```text
proprioception + target
```

Critic 训练时还可以额外看到：

```text
privileged
```

所以 Actor 和 Critic 的输入可以不同，这称为 asymmetric actor-critic。

---

# 四、第二步：Actor 和 Critic 前向传播

假设当前是 rollout 的第 $t$ 步。

## 1. Actor 输出动作分布

当前观测送入 Actor：

$$
o_t
\longrightarrow
\mu_t,\sigma_t
$$

形状：

```text
mu_t    [4096,28]
sigma_t [4096,28]
```

然后从高斯分布中采样：

$$
a_t\sim\mathcal N(\mu_t,\sigma_t^2)
$$

得到：

```text
action_t [4096,28]
```

训练时使用采样动作，是为了探索。

测试时通常直接使用：

$$
a_t=\mu_t
$$

这样动作更加确定。

## 2. 计算动作的对数概率

对已经采样出的动作，计算：

$$
\log\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)
$$

对于对角高斯分布：

$$
\log\pi(a_t\mid o_t)
=

\sum_{i=1}^{28}
-\frac12
\left[
\frac{(a_{t,i}-\mu_{t,i})^2}{\sigma_{t,i}^2}
+
2\log\sigma_{t,i}
+
\log(2\pi)
\right]
$$

28 个维度相加后，每个环境只剩一个标量：

```text
old_log_prob_t [4096]
```

之所以叫 `old_log_prob`，是因为这批数据是由更新前的旧策略产生的。

## 3. Critic 预测当前状态价值

Critic 同时输出：

$$
V_{\phi_{\mathrm{old}}}(o_t)
$$

得到：

```text
old_value_t [4096,1]
```

所以一次前向传播得到：

```text
action       [4096,28]
old_log_prob [4096]
old_value    [4096,1]
mu           [4096,28]
sigma        [4096,28]
```

它们的关系是：

```text
Actor：
obs → mu、sigma → action、old_log_prob

Critic：
obs → old_value
```

---

# 五、第三步：环境执行动作

`action [4096,28]` 经过缩放和控制转换后，被发送给 IsaacGym。

例如：

```text
action[:,0:3]   → 根部平移控制
action[:,3:6]   → 根部旋转控制
action[:,6:28]  → 22 个关节控制
```

IsaacGym 前进一步：

$$
s_t,a_t
\longrightarrow
s_{t+1}
$$

然后环境计算：

```text
reward_t   [4096]
done_t     [4096]
next_obs_t
```

于是得到一条 transition：

$$
(o_t,a_t,r_t,d_t,o_{t+1})
$$

但 PPO 还会额外保存：

$$
\log\pi_{\mathrm{old}}(a_t\mid o_t)
$$

和：

$$
V_{\mathrm{old}}(o_t)
$$

完整保存为：

```python
transition = {
    "obs":          obs_t,
    "action":       action_t,
    "reward":       reward_t,
    "done":         done_t,
    "old_log_prob": old_log_prob_t,
    "old_value":    old_value_t,
}
```

---

# 六、第四步：连续收集 H 个环境步

PPO 不会执行一步就更新一次。

它会让每个环境连续运行 $H$ 步：

```text
t = 0
t = 1
t = 2
...
t = H - 1
```

Rollout Buffer 最终包含：

```text
observations  [H,4096,...]
actions       [H,4096,28]
rewards       [H,4096]
dones         [H,4096]
old_values    [H,4096]
old_log_probs [H,4096]
```

总样本数：

$$
N=H\times4096
$$

例如假设：

$$
H=16
$$

那么：

$$
N=16\times4096=65536
$$

一轮 rollout 就收集 65536 条 transition。

---

# 七、第五步：计算最后状态的价值

Rollout 到第 (H-1) 步后，还需要 Critic 对最后一个状态进行估值：

$$
V(s_H)
$$

得到：

```text
last_value [4096]
```

为什么需要它？

因为最后一个 rollout step 不一定等于 episode 真正结束。虽然数据只收集到了第 (H-1) 步，但之后仍可能继续获得奖励。

因此需要用 $V(s_H)$ 估计没有实际展开的未来回报，这叫 bootstrap。

---

# 八、第六步：计算 TD Error

对于每一个时间步：

$$
\delta_t
=

r_t
+
\gamma(1-d_t)V(s_{t+1})
-

V(s_t)
$$

它比较两件事：

Critic 原先预测：

$$
V(s_t)
$$

执行动作后实际观察到的“一步奖励加下一状态价值”：

$$
r_t+\gamma V(s_{t+1})
$$

如果：

$$
\delta_t>0
$$

说明结果比 Critic 原来预期更好。

如果：

$$
\delta_t<0
$$

说明结果比预期差。

例如：

$$
V(s_t)=5
$$

$$
r_t=1,\qquad V(s_{t+1})=6,\qquad\gamma=0.99
$$

则：

$$
\delta_t
=

1+0.99\times6-5

=
1.94
$$

说明执行这个动作后的结果比原先预计好。

---

# 九、第七步：用 GAE 计算 Advantage

PPO 真正训练 Actor 时，不直接使用 reward，而使用 Advantage：

$$
A_t
$$

Advantage 表示：

> 当前动作相对于当前状态下策略的平均表现，到底好多少或差多少。

GAE 的递归公式是：

$$
A_t
=

\delta_t
+
\gamma\lambda(1-d_t)A_{t+1}
$$

从 rollout 最后一步向前计算：

```python
gae = 0

for t in reversed(range(H)):
    delta = (
        reward[t]
        + gamma * next_value * (1 - done[t])
        - value[t]
    )

    gae = (
        delta
        + gamma * lambda_ * (1 - done[t]) * gae
    )

    advantage[t] = gae
    next_value = value[t]
```

最终得到：

```text
advantages [H,4096]
```

## Advantage 的含义

如果：

$$
A_t>0
$$

表示这个动作比平均水平好，之后应该增加它的概率。

如果：

$$
A_t<0
$$

表示这个动作比平均水平差，之后应该降低它的概率。

这就是 Actor 更新的核心信号。

---

# 十、第八步：计算 Critic 的监督目标 Return

Critic 需要一个目标值来训练。

通常构造：

$$
R_t
=

A_t+V_{\mathrm{old}}(s_t)
$$

得到：

```text
returns [H,4096]
```

所以：

```text
advantage
→ 用来训练 Actor

return
→ 用来训练 Critic
```

它们不是同一个量。

---

# 十一、第九步：标准化 Advantage

通常会对整批 Advantage 做标准化：

$$
\hat A_t
=

\frac{
A_t-\operatorname{mean}(A)
}{
\operatorname{std}(A)+\varepsilon
}
$$

标准化后：

```text
均值约为 0
标准差约为 1
```

目的不是改变哪些动作是好动作，而是稳定梯度尺度。

正 Advantage 仍然大多为正，负 Advantage 仍然大多为负。

---

# 十二、第十步：把 Rollout 展平并划分 mini-batch

原始数据形状为：

```text
[H,4096,...]
```

展平后：

```text
obs           [N,...]
actions       [N,28]
old_log_prob  [N]
old_value     [N]
advantages    [N]
returns       [N]
```

其中：

$$
N=H\times4096
$$

然后随机打乱，划分为多个 mini-batch。

例如总共有 65536 个样本，mini-batch size 是 8192，那么每个 PPO epoch 有 8 个 mini-batch。

---

# 十三、第十一步：重新计算新策略概率

现在开始更新网络。

取出一个 mini-batch：

```text
obs            [M,...]
actions        [M,28]
old_log_prob   [M]
old_value      [M]
advantages     [M]
returns        [M]
```

把相同的 `obs` 再输入当前 Actor，得到：

```text
new_mu    [M,28]
new_sigma [M,28]
```

这里不重新采样动作。

而是对 Buffer 中已经执行过的旧动作 `actions`，计算它在当前新策略下的概率：

$$
\log\pi_\theta(a_t\mid o_t)
$$

得到：

```text
new_log_prob [M]
```

于是现在有：

```text
old_log_prob：
动作在收集数据时的旧策略概率

new_log_prob：
同一个动作在当前新策略下的概率
```

---

# 十四、第十二步：计算 PPO 概率比

PPO 定义：

$$
\rho_t(\theta)
=

\frac{
\pi_\theta(a_t\mid o_t)
}{
\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)
}
$$

实际使用 log probability 计算：

$$
\rho_t
=

\exp
\left(
\log\pi_\theta(a_t\mid o_t)
-

\log\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)
\right)
$$

代码形式：

```python
ratio = torch.exp(new_log_prob - old_log_prob)
```

解释如下：

```text
ratio = 1.0
新旧策略给该动作的概率相同

ratio = 1.2
新策略把该动作概率提高了 20%

ratio = 0.8
新策略把该动作概率降低了 20%
```

---

# 十五、第十三步：普通 Policy Gradient 为什么不够稳定

最简单的策略目标是：

$$
L^{PG}
=

\mathbb E[\rho_t A_t]
$$

训练时最小化：

$$
L_{\mathrm{actor}}
=

-\mathbb E[\rho_t A_t]
$$

如果 $A_t>0$，优化器会增大 $\rho_t$，提高好动作概率。

如果 $A_t<0$，优化器会减小 $\rho_t$，降低坏动作概率。

问题是，某个 Advantage 很大时，网络可能一次改变太多。

例如：

```text
旧策略给某动作的概率：0.01
更新后变成：0.30
```

策略突然大幅变化，刚收集的 rollout 就不再适合训练当前策略。

PPO 的核心就是限制这种变化。

---

# 十六、第十四步：PPO Clipping

定义裁剪范围：

$$
[1-\epsilon,1+\epsilon]
$$

常见示例是：

$$
\epsilon=0.2
$$

于是裁剪范围为：

$$
[0.8,1.2]
$$

PPO 的 clipped objective 是：

$$
L^{\mathrm{clip}}
=

\mathbb E
\left[
\min
\left(
\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right)
\right]
$$

Actor Loss 为：

$$
L_{\mathrm{actor}}
=

-L^{\mathrm{clip}}
$$

## 情况一：Advantage 为正

假设：

$$
A_t=2
$$

并且：

$$
\rho_t=1.5
$$

说明新策略把好动作概率提高了 50%。

未裁剪项：

$$
1.5\times2=3
$$

裁剪后：

$$
1.2\times2=2.4
$$

PPO 取较小的 2.4。

意思是：

> 这是个好动作，但它的概率已经提高得够多了，不再鼓励继续大幅提高。

## 情况二：Advantage 为负

假设：

$$
A_t=-2
$$

并且：

$$
\rho_t=0.5
$$

说明新策略把坏动作概率降低了一半。

未裁剪项：

$$
0.5\times(-2)=-1
$$

裁剪项：

$$
0.8\times(-2)=-1.6
$$

取较小值：

$$
-1.6
$$

这会阻止策略把坏动作的概率一次降低过多。

PPO Clip 的作用是：

```text
好动作概率不能一次增加太多
坏动作概率不能一次减少太多
```

它不要求 ratio 永远在 $[0.8,1.2]$ 内，而是在超出范围后停止进一步奖励这种过度变化。

---

# 十七、第十五步：计算 Critic Loss

当前 Critic 对同一个状态重新预测：

$$
V_\phi(s_t)
$$

得到：

```text
new_value [M]
```

目标是之前计算出的：

```text
returns [M]
```

最基础的 Value Loss：

$$
L_{\mathrm{value}}
=

\frac12
\mathbb E
\left[
(V_\phi(s_t)-R_t)^2
\right]
$$

意思是：

> Critic 原来预测当前状态未来能获得多少奖励，现在根据实际 rollout 结果修正自己的预测。

有些实现还使用 Value Clipping，防止 Critic 一次变化过大。

---

# 十八、第十六步：计算 Entropy Bonus

Actor 的高斯分布有一个熵：

$$
\mathcal H(\pi_\theta)
$$

它表示策略有多随机。

```text
sigma 大
→ 动作分布更宽
→ 探索更多
→ entropy 高

sigma 小
→ 动作更确定
→ 探索更少
→ entropy 低
```

如果完全不鼓励熵，策略可能过早把标准差压得很小，只会输出一种动作。

所以总损失中通常加入熵奖励：

$$
-c_e\mathcal H(\pi_\theta)
$$

这样在训练早期能维持一定探索。

---

# 十九、第十七步：构造总损失

常见总损失为：

$$
L_{\mathrm{total}}
=

L_{\mathrm{actor}}
+
c_vL_{\mathrm{value}}
-

c_e\mathcal H(\pi_\theta)
$$

其中：

* $L_{\mathrm{actor}}$：PPO clipped policy loss；
* $L_{\mathrm{value}}$：Critic 价值回归损失；
* $\mathcal H$：策略熵；
* $c_v$：Critic Loss 权重；
* $c_e$：Entropy 权重。

注意 PPO 实现通常把 Actor 和 Critic 合在一个优化器里更新，但它们的损失来源不同：

```text
Actor：
根据 Advantage 改变动作概率

Critic：
根据 Return 修正状态价值预测
```

---

# 二十、第十八步：反向传播并更新参数

执行：

```python
optimizer.zero_grad()

total_loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_grad_norm
)

optimizer.step()
```

更新内容包括：

```text
Actor 网络参数 θ
Critic 网络参数 φ
可能还包括 Actor 的 log_std 参数
```

执行一次 `optimizer.step()`，才完成一次真正的神经网络参数更新。

---

# 二十一、第十九步：对同一批 Rollout 训练多个 Epoch

PPO 通常不会只使用一次刚收集的数据。

它会对这批 rollout 数据进行多个 PPO epoch：

```text
PPO epoch 1：
随机打乱，遍历所有 mini-batch

PPO epoch 2：
再次打乱，遍历所有 mini-batch

PPO epoch 3：
再次打乱，遍历所有 mini-batch
```

每个 mini-batch 都执行一次：

```text
前向传播
→ 计算 new_log_prob 和 new_value
→ PPO Loss
→ backward
→ optimizer.step()
```

但不能使用太多 epoch。

因为 rollout 是旧策略产生的，而参数更新后，当前策略逐渐远离旧策略。训练次数过多，会破坏 PPO 近似 on-policy 的前提。

---

# 二十二、第二十步：丢弃旧 Rollout，重新采样

完成规定数量的 PPO epoch 后，这批 rollout 数据不再继续使用。

然后：

```text
更新后的 Actor 与 Critic
        ↓
重新与 4096 个环境交互
        ↓
收集下一批 H 步 rollout
        ↓
重新计算 Advantage 和 Return
        ↓
再次执行 PPO 更新
```

这就是 PPO 的主循环。

---

# 二十三、为什么 PPO 被称为 On-policy 算法

PPO 收集的数据来自：

$$
\pi_{\theta_{\mathrm{old}}}
$$

更新后得到：

$$
\pi_\theta
$$

虽然 PPO 允许对同一批数据训练几个 epoch，但不能长期保存大量旧数据反复训练。

因为旧数据中的动作来自旧策略，和当前策略差异越来越大。

所以 PPO 通常没有像 SAC、DDPG 那样的大型长期 Replay Buffer。

它的模式是：

```text
收集一批当前策略数据
→ 使用几轮
→ 丢弃
→ 重新收集
```

---

# 二十四、一次 Environment Step、一次 Optimizer Step 和一次 PPO Iteration

这三个概念必须区分。

## Environment Step

4096 个环境各执行一次动作：

```text
obs
→ action
→ IsaacGym 前进一步
→ reward、next_obs
```

这叫一次环境 step。

## Optimizer Step

一个 mini-batch 计算 Loss 后：

```python
loss.backward()
optimizer.step()
```

这叫一次神经网络参数更新 step。

## PPO Iteration

一轮完整 PPO iteration 通常包括：

```text
收集 H 个环境 step
        ↓
计算 GAE 和 Return
        ↓
训练若干 PPO epoch
        ↓
包含多个 optimizer step
```

所以：

```text
1 次 PPO iteration
包含 H 次并行环境 step
以及多个 optimizer step
```

---

# 二十五、放回你的 4096 环境中看

假设只作说明：

```text
B = 4096
H = 16
PPO epochs = 4
mini-batch size = 8192
```

一轮 rollout 收集：

$$
4096\times16=65536
$$

条 transition。

每个 epoch 有：

$$
65536/8192=8
$$

个 mini-batch。

4 个 PPO epoch 共执行：

$$
4\times8=32
$$

次 `optimizer.step()`。

完整过程是：

```text
4096 个环境连续运行 16 步
        ↓
得到 65536 条 transition
        ↓
计算 65536 个 Advantage 和 Return
        ↓
分成 8 个 mini-batch
        ↓
训练 4 个 epoch
        ↓
共更新网络 32 次
        ↓
丢弃 rollout
        ↓
重新收集下一批数据
```

这些数值只是为了说明数量关系，实际的 $H$、epoch 和 mini-batch size 要以你的配置为准。

---

# 二十六、完整算法伪代码

```python
initialize actor parameters theta
initialize critic parameters phi

obs = env.reset()

while training:

    rollout_buffer.clear()

    # 1. 用旧策略收集 H 步数据
    for t in range(H):

        mu, sigma = actor(obs)

        dist = Normal(mu, sigma)
        action = dist.sample()

        old_log_prob = dist.log_prob(action).sum(dim=-1)
        old_value = critic(obs)

        next_obs, reward, done, info = env.step(action)

        rollout_buffer.add(
            obs=obs,
            action=action,
            reward=reward,
            done=done,
            old_log_prob=old_log_prob,
            old_value=old_value,
        )

        obs = next_obs

    # 2. 对最后状态进行 bootstrap
    last_value = critic(obs)

    # 3. 从后往前计算 GAE 和 Return
    advantages, returns = compute_gae(
        rewards=rollout_buffer.rewards,
        dones=rollout_buffer.dones,
        values=rollout_buffer.old_values,
        last_value=last_value,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    advantages = normalize(advantages)

    # 4. 对同一批 rollout 训练多个 epoch
    for epoch in range(num_ppo_epochs):

        for minibatch in rollout_buffer.iter_minibatches():

            new_mu, new_sigma = actor(minibatch.obs)
            new_dist = Normal(new_mu, new_sigma)

            new_log_prob = new_dist.log_prob(
                minibatch.action
            ).sum(dim=-1)

            ratio = torch.exp(
                new_log_prob - minibatch.old_log_prob
            )

            surrogate_1 = ratio * minibatch.advantage

            surrogate_2 = torch.clamp(
                ratio,
                1.0 - clip_epsilon,
                1.0 + clip_epsilon,
            ) * minibatch.advantage

            actor_loss = -torch.min(
                surrogate_1,
                surrogate_2,
            ).mean()

            new_value = critic(minibatch.obs)

            value_loss = 0.5 * (
                new_value - minibatch.return_target
            ).pow(2).mean()

            entropy = new_dist.entropy().sum(dim=-1).mean()

            total_loss = (
                actor_loss
                + value_coef * value_loss
                - entropy_coef * entropy
            )

            optimizer.zero_grad()
            total_loss.backward()
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
```

---

# 二十七、最终抓住 PPO 的四个核心量

PPO 最核心的不是所有张量，而是下面四个概念。

第一，策略：

$$
\pi_\theta(a_t\mid s_t)
$$

决定动作概率。

第二，价值：

$$
V_\phi(s_t)
$$

预测未来累计奖励。

第三，优势：

$$
A_t
$$

判断刚才这个动作比平均水平好还是差。

第四，概率比：

$$
\rho_t
=

\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

判断策略更新后，对这个动作的概率改变了多少。

于是 PPO 的核心逻辑可以压缩成：

```text
动作执行后结果比预期好
→ Advantage > 0
→ 增加该动作概率

动作执行后结果比预期差
→ Advantage < 0
→ 降低该动作概率

但无论增加还是降低
→ 每次都不能改变太多
→ 使用 PPO Clip 限制更新
```

整个算法链路就是：

```text
状态
 ↓
Actor 输出动作分布
 ↓
采样并执行动作
 ↓
环境返回奖励和下一状态
 ↓
Critic 估计长期价值
 ↓
GAE 判断动作比预期好多少
 ↓
PPO Ratio 比较新旧策略
 ↓
Clip 限制策略变化
 ↓
更新 Actor 和 Critic
 ↓
重新采样数据
```
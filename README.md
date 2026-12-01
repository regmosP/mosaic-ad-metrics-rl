# MOSAIC 可训练/推理基线

此实现提供可运行的 NumPy 基线，而不是依赖 PyTorch 的深度网络。它包括：有界二阶交互特征、CTR 和 engagement/CPE 分类、延迟右删失 CVR + 全曝光空间 CTR×CVR 联合损失、多预测窗 LTV、时间外温度校准、模型持久化/推理，以及相对 incumbent 的 contextual bandit 维护策略。

## 环境

需要 Python 3.10 或更新版本，以及 NumPy 1.24 到 2.x。当前训练、推理和命令行代码只使用标准库与 NumPy；无需 PyTorch、pandas 或 scikit-learn。

```powershell
py -m pip install -r requirements.txt
```

## 数据约定

训练数据为 NumPy NPZ 文件，至少含 `X`（`N x D` 数值矩阵）。训练代码会以训练集均值填补缺失值并标准化。类别特征应先用训练集拟合的编码器转为数值；线上必须复用相同列顺序和编码规则。

标签数组可包含：

| 键 | 含义 |
|---|---|
| `ctr` | 曝光是否点击，0/1；缺失填 NaN |
| `cpe` | engagement 是否发生，0/1；当前实现将 CPE 定义为互动率预测 |
| `cpe_cost` | 可选：已发生互动样本对应的非负成本；训练条件成本回归头 |
| `ltv_horizons` | 可选 `[N,K]` 多窗口净 LTV，如 1/7/30/90 天；每列只在对应窗口成熟后填写 |
| `clicked` | 是否点击，0/1；CVR 只在点击样本上训练 |
| `cvr_event` | 点击后转化是否已观测，1=转化事件，0=右删失 |
| `cvr_delay` | 转化样本从点击到转化的天数，事件样本必填 |
| `cvr_followup` | 未转化点击样本已观察天数，删失样本必填 |
| `cvr` | 固定成熟窗内是否转化，成熟评估标签；训练延迟似然不依赖它 |
| `ltv` | 已完成固定预测窗 H 的非负净 LTV；与 `ltv_horizons` 二选一 |

缺失任务可省略对应键。CVR 延迟使用特征条件 Weibull 分布（形状初始为 1，即指数分布特例）；LTV 使用每窗口 `log1p` 平方误差。实现 ESMM 式全曝光联合项：未点击曝光是联合点击转化事件的有效负例；点击但标签尚未成熟的样本不进入联合项。提供 `cpe_cost` 时，对发生互动样本训练条件成本头，并输出成本/互动及预期每曝光支出。生产使用前需依据真实延迟曲线和 LTV 分布验证假设。当前输入必须是数值矩阵；特征字典映射、类别词表、归因和去重由上游数据管道提供。

## 训练和推理

```powershell
py mosaic_cli.py train train.npz predictor.npz
py mosaic_cli.py predict predictor.npz inference_features.npz predictions.npz --cvr-horizon-days 7
```

预测输出含 `ctr`、互动概率、可选条件互动成本、预期每曝光支出、最终点击后转化概率、指定天数内转化概率、Weibull 延迟率与形状及每个 LTV 窗口的预测值。

Python API：

```python
from mosaic_predictor import MOSAICPredictor

model = MOSAICPredictor().fit(X_train, labels_train)
model.save("predictor.npz")
pred = MOSAICPredictor.load("predictor.npz").predict(X_batch)
p_conversion_7d = pred["cvr_probability_by_horizon"](7.0)
```

校准必须使用独立、时间后移且标签成熟的校准 cohort，再保存校准后的模型：

```python
model.calibrate(X_cal, y_cal).save("predictor_calibrated.npz")
```

后续周期可加载旧模型做真正 warm-start 增量训练；它复用标准化器、交互映射、参数和 Adam 状态，并以动作中的 `anchor_strength` 限制近期更新偏离旧参数。建议将近期与历史回放样本合并后传入 `sample_weight`；更新权重后校准温度会自动清零，需重新校准：

```python
model = MOSAICPredictor.load("predictor_calibrated.npz")
model.fit(X_new_window, labels_new_window, action=action, warm_start=True)
model.calibrate(X_new_cal, labels_new_cal).save("predictor_next.npz")
```

## 持续优化周期

维护策略选择预定义的 `MaintenanceAction`（训练轮数、学习率、四任务损失权重）。每周期运行顺序：

1. 用**当时可见的历史数据**生成漂移、风险、成熟率、资源等状态向量。
2. 初次动作支持收集仅能在预先批准的 shadow/canary 中调用 `bandit.choose_with_propensity(state, warmup=True)`；把返回的 propensity 一并写入日志。不能在线无约束探索。
3. 选中的 action 传给 `MOSAICPredictor.fit(..., action=action)`，每个动作实验使用相同时间切分和数据快照。
4. 在未来的滚动验证 cohort 上算四任务损失。CVR 只对已成熟点击队列评价，LTV 只对完整 H 窗 cohort 评价。
5. 调用 `reward_from_losses(before, after, resource_cost=...)` 计算同一 cohort 上相对 incumbent 的奖励，再调用 `bandit.observe(state, action.name, reward, propensity)`。
6. 保存 bandit 状态；持续保留 incumbent 和回滚门槛。发布之前用独立时间段、按用户/时间块重采样，检查各任务与群体护栏。

```python
from mosaic_predictor import SafeMaintenanceBandit, reward_from_losses

bandit = SafeMaintenanceBandit(min_support=30, incumbent="balanced")
state = [0.04, 0.12, 0.08, 0.93, 0.7]  # 必须固定特征定义/顺序
action, propensity = bandit.choose_with_propensity(state)  # 也写入外部日志
candidate = MOSAICPredictor().fit(X_train, labels_train, action=action)
# 对 incumbent 与 candidate 在完全相同的成熟时间窗分别评估
reward = reward_from_losses(loss_before, loss_after, resource_cost=0.2)
bandit.observe(state, action.name, reward, propensity)
bandit.save("maintenance_policy.json")
```

**安全含义**：这里的 bandit 是一周期 contextual RL 特例，只会在动作列表里选训练配置；不实现多步 IQL，也不提供 DR 离线评估的统计保证。LCB 现在按相同状态比较候选动作与 incumbent，但仍是基于线性估值/工程不确定度的护栏，不等于策略价值的统计证明。正式因果/策略价值结论仍须在同步随机对照或独立日志上评估，并做倾向概率、overlap/ESS 检查及用户/时间块 bootstrap。不要把验证集奖励反馈到用于调参的最终测试集。

**本版实际升级**：训练时最多生成 1000 个固定随机二阶交互及缺失指示；CTR 与成熟全空间点击转化联合训练；CVR 使用 Weibull 延迟右删失似然；LTV 可用 `[N,K]` 多窗口标签；概率头支持时间外温度校准；可选训练 CPE 条件成本头；增量更新支持 warm-start、proximal 锚定和持久 Adam 状态；梯度做全局裁剪；动作日志记录 propensity。序列网络、MMoE/PLE、Tweedie/分位 LTV 和正式 DR policy evaluation 是后续工作。

## 部署前必做

- 通过时间切分拟合并保存特征编码/标准化规则；防止未来特征泄漏。
- 对 CVR 延迟族、成熟窗及 LTV 标签口径做业务校验；在高删失或退款场景考虑生存/多阶段模型。
- 独立验证校准误差、群体风险、CPE 分母支持、资源开销和模型漂移；注册回滚阈值。
- 对 bandit action 做 propensity 日志、受控支持收集和离线评估。此 NumPy 线性版本作为可运行基线，性能未经过业务数据验证。

# 用强化学习持续优化 CTR、CVR、CPE 与 LTV 预测：研究方案

**暂定方法名：MOSAIC-RL**（Maturity-aware, Off-policy Safe Adaptation for Interdependent Conversion metrics）

## 新颖性边界

不能保证算法“没有被其他人用过”。有限检索无法排除未公开工业系统、专利或不同命名的等价方案。以下是研究假设而非优先权声明；投稿前应在 ACM DL、IEEE Xplore、OpenAlex、Crossref、arXiv、Google Patents/WIPO 做可复现检索并请领域作者复核。

已发现直接相关先例：WWW 2023 的 RMTL 用 actor-critic 动态调节多任务损失权重；NeurIPS 2025 研究广告影响的 contextual RL 与延迟长期奖励；CVR 有延迟反馈与后点击校准；广告 LTV 有跨域迁移。因此上述单项都不能独自作为新颖性主张。

**待验证差异点**：RL 动作是四个预测头的模型维护干预（校准、重放采样、共享/私有专家路由、标签成熟窗口、更新频率），而非曝光/出价策略；以标签成熟度和延迟删失校正滚动验证奖励；用约束式离线策略在风险预算内选维护动作；奖励度量预测风险、校准与漂移适应。本轮有限检索未找到完全相同组合，但不等于保证无人使用。

## 任务定义

底层模型可用共享序列/上下文编码器、分任务专家及四个输出头；MOSAIC-RL 周期性决定下个训练周期的维护动作。

- **CTR**：曝光后点击概率。
- **CVR**：明确 impression-to-conversion 或 click-to-conversion；建议主报 click-to-conversion，并另报 impression-to-conversion。延迟转化须按成熟窗或删失似然处理。
- **CPE**：口径不统一。本文假设预测 engagement 概率/数量；若指每次互动成本，则分开预测互动概率与成本，再计算比率、传播不确定性。比率本身不是监督标签。
- **LTV**：固定窗 H 内折扣净值 \(\sum_{k=1}^{H}\gamma^{k-1}(revenue_k-refund_k)\)，采用 Tweedie/两阶段分布输出和区间校准。固定币种、归因窗、退款口径。

## MDP 与算法

**状态**：每周期汇总各头成熟样本量、延迟/删失分布、校准误差、log loss/Brier/MAE、分群误差、特征与预测漂移、头间误差相关性、资源及近期动作结果。只用当时可见数据；标签成熟后才能计奖励。

**动作**：有限字典——(1) 保持/温度/分群温度/保序校准；(2) 近期与旧数据重放比例档位；(3) 跳过/小步/全量增量训练；(4) 共享专家比例或梯度冲突处理档位；(5) 成熟标签或延迟反馈似然；(6) LTV 保留基线、更新尾部分布或重校准。先设 20–50 个离散组合动作，受资源和业务约束。初期不让 RL 改曝光、竞价或预算。

待标签成熟后计算奖励：CTR/CVR/CPE 用加权 log loss、Brier；LTV 用归一化 Tweedie deviance/MAE；附加 ECE、校准斜率、关键分群最差分位风险：

\[
r_t=-\sum_{j\in\{CTR,CVR,CPE,LTV\}}w_j\Delta\mathcal{L}_{j,t}-\lambda_c\Delta ECE_t-\lambda_g\mathrm{WorstGroupRisk}_t-\lambda_k Cost(a_t).
\]

实验前固定权重并报告 Pareto 前沿。延迟转化用生存/延迟反馈似然或逆删失概率加权，截断权重并做敏感性分析。LTV 只在目标窗成熟后评价。

**策略学习与安全**：用离线日志训练保守 Q-learning 或 IQL；用交叉拟合 doubly robust (DR) 价值和 bootstrap 置信下界评估候选动作。只允许有足够动作支持，且 DR 下界不劣于基线超过 \(\epsilon\) 的动作。先 shadow，再小流量 canary；保留 control 和头级回滚阈值。状态转移数据不足时退回 contextual bandit。

## 完整数学定义与训练逻辑

## 优化版算法：交互、全空间 CVR、多窗 LTV 与相对安全维护

上一节给出原始可实现定义。优化版在模型端加入低成本特征交互、全曝光空间 CTR×CVR 联合目标、验证集温度校准和多预测窗 LTV；维护策略按相同状态下相对 incumbent 的保守收益筛选。当前 NumPy 实现已实现交互项、ESMM 式联合损失、温度校准、多窗 LTV 和可选 CPE 成本回归头。序列编码器、MMoE/PLE 神经专家仍是下一阶段架构升级，不能把现有线性头描述为已实现这些模型。

### A. 有界二阶特征交互

标准化特征 \(z_i\) 扩展为

\[
\phi(x_i)=[z_i;\{z_{iu}z_{iv}:(u,v)\in\mathcal P\};1],\qquad
|\mathcal P|\le 1000.
\]

其中 \(\mathcal P\) 是固定随机种子生成并随模型保存的特征对集合。四头线性层在 \(\phi(x)\) 上训练，可表示部分二阶交互，计算量受上限约束。这是 MMoE/PLE 的轻量可运行替代，不等价于深层共享专家网络。

### A2. Weibull 延迟反馈

延迟分布改为特征条件 Weibull：\(\lambda_i=softplus(u_i^T\phi(x_i))\)，\(k_i=softplus(v_i^T\phi(x_i))\)：

\[
S_i(t)=\exp[-(\lambda_i t)^{k_i}],\quad
F_i(t)=1-S_i(t),\quad
f_i(t)=k_i\lambda_i^{k_i}t^{k_i-1}S_i(t).
\]

把本节前述延迟似然中的 \(F_i,f_i\) 换为上述函数即可；当 \(k_i=1\) 时退化为指数分布。推理的固定窗 CVR 为 \(q_iF_i(T)\)。这是训练稳定性与拟合提升假设，需按时间、广告主分层检查延迟校准和成熟 cohort log loss。

### B. ESMM 式全曝光空间目标

令 \(p_i=P(click\mid x_i)\)，\(q_i=P(conversion\mid click,x_i)\)，全曝光空间转化概率为

\[
PCTCVR_i=p_iq_i.
\]

点击头继续用全曝光 CTR 交叉熵。转化联合项在**未点击曝光**及成熟点击结果上计算：

\[
\mathcal L_{CTCVR}=-\sum_{i\in\mathcal M_{joint}}w_i
[y_i^{ct}\log(p_iq_i)+(1-y_i^{ct})\log(1-p_iq_i)],
\]

其中 \(y_i^{ct}=1\) 仅表示成熟的点击且转化事件；未点击行为是此联合事件的有效负例，尚未成熟的点击样本不放进该项。点击样本另用延迟似然 \(\mathcal L_{delay}\) 监督 \(q_i\) 与转化延迟。组合 CVR 目标为

\[
\mathcal L_{CVR}^{opt}=\mathcal L_{delay}+\lambda_{ct}\mathcal L_{CTCVR}.
\]

联合项对 CTR 与 CVR logits 的梯度为，令 \(u=pq\)、\(z_p=logit(p)\)、\(z_q=logit(q)\)：

\[
\frac{\partial \ell_{CTCVR}}{\partial z_p}
=\left(-\frac y u+\frac{1-y}{1-u}\right)u(1-p),\quad
\frac{\partial \ell_{CTCVR}}{\partial z_q}
=\left(-\frac y u+\frac{1-y}{1-u}\right)u(1-q).
\]

这让未点击曝光也训练全空间转化目标，减轻只在点击样本训练 CVR 的选择偏差；它不自动解决所有曝光偏差，仍需时间外评估及随机/倾向分数设计。

### C. 多预测窗 LTV

令 \(\mathcal H=(h_1,\ldots,h_K)\) 为 LTV 窗口集合，例如 1/7/30/90 天。每个窗口输出 \(\hat y_{ik}=softplus(v_k^T\phi(x_i))\)，损失为

\[
\mathcal L_{LTV}=\sum_{k=1}^{K}\omega_k
\frac{\sum_i m_{ik}w_i(\log(1+y_{ik})-\log(1+\hat y_{ik}))^2}
{\sum_i m_{ik}w_i+\epsilon},
\]

其中 \(m_{ik}=1\) 仅当用户已经完整走完窗口 \(h_k\)。每个 horizon 独立掩码，不能把未成熟的未来收入当作零。NumPy 版本接受 `ltv_horizons: [N,K]`，旧的 `ltv: [N]` 仍对应单窗。正式实验可替换为 Tweedie/分位数损失，并检查 \(\hat y(h_{k+1})\ge\hat y(h_k)\) 是否符合净收入定义（若退款可使净 LTV 下降，则不强加单调约束）。

### D. 时间外校准

在单独的时间后移校准集上，对每个概率头学习温度 \(T_j>0\)：

\[
T_j^*=\arg\min_{T>0}-\sum_{i\in\mathcal C_j}
[y_i\log\sigma(z_{ij}/T)+(1-y_i)\log(1-\sigma(z_{ij}/T))].
\]

推理概率为 \(\hat p_{ij}=\sigma(z_{ij}/T_j^*)\)。温度仅用于推理校准，不应用校准集训练网络；用比率/阈值业务决策前需另外确认 calibration cohort 与线上分布相符。实现采用对数网格一维搜索，校准集单独调用 `model.calibrate(X_cal, y_cal)`。

### E. CPE 条件成本头

若 `cpe_cost` 表示已发生互动样本对应的非负成本 \(c_i\)，成本头预测 \(\hat c_i=\max(0,\exp(v_c^T\phi(x_i))-1)\)，只在互动样本训练：

\[
\mathcal L_{CPE-cost}=\frac{\sum_i m_i^{eng}w_i[\log(1+c_i)-v_c^T\phi(x_i)]^2}{\sum_i m_i^{eng}w_i+\epsilon}.
\]

若有每曝光预期成本语义，预测 \(p_i^{eng}\hat c_i\)；若业务 CPE 是总花费除以互动数，则聚合窗口内计算 \(\sum_i\hat{spend}_i/\sum_i p_i^{eng}\)，同时报告分母支持和置信区间，不能简单平均单样本比率。

### F. 相对 incumbent 的维护动作安全门

对每个动作 \(a\) 用上下文线性模型估计同一状态下的验证奖励均值 \(\hat r_a(s)\) 和不确定度 \(se_a(s)\)。相对于 incumbent \(a_0\) 的保守增益为

\[
LCB_{a-a_0}(s)=\hat r_a(s)-\hat r_{a_0}(s)
-z_{1-\alpha}\sqrt{se_a^2(s)+se_{a_0}^2(s)}.
\]

只允许成熟样本数至少 \(n_{min}\)、且 \(LCB_{a-a_0}(s)\ge-\epsilon\) 的非基线动作进入 UCB 选取；否则执行 incumbent。奖励来自同一时间窗、同一成熟 cohort 的相对风险变化：

\[
r(a,s)=\sum_j w_j\frac{L_j^{base}-L_j^{a}}{L_j^{base}+\epsilon_0}
-\lambda_c Cost(a).
\]

动作支持收集须限定在预注册白名单的 shadow/canary，并记录 propensity。该 NumPy bandit 是单步维护控制器；需在随机化的同期对照/独立日志上评估，不能把其工程 LCB 当成 DR 离线策略评估保证。

### G. 持续增量训练与 AdamW

完整训练用小批量梯度 \(g_t\)，对任务合并后作一次全局裁剪：

\[
\tilde g_t=g_t\min(1,c/(\|g_t\|_2+\epsilon)),\quad
m_t=\beta_1m_{t-1}+(1-\beta_1)\tilde g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)\tilde g_t^2,
\]
\[
\theta_t=\theta_{t-1}-\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}
-\eta\lambda\theta_{t-1}.
\]

`fit(..., warm_start=True)` 固定既有特征均值、尺度、交互项和模型权重，在新训练窗继续优化并延续 Adam 状态；额外 proximal 锚定到周期开始参数 \(\theta_0\)：

\[
\mathcal L_{anchor}=\mathcal L_{new}+\frac{\lambda_a}{2}\|\theta-\theta_0\|_2^2,
\qquad g_{anchor}=g_{new}+\lambda_a(\theta-\theta_0).
\]

锚定强度 \(\lambda_a\) 是动作字段，能缓解仅用近期数据微调导致的遗忘；也应混入历史回放数据，并用漂移强度决定近期/历史占比。任何权重更新后把温度校准器重置为 1，要求用新的时间后移 calibration cohort 重新校准。冷启动/特征列改变时必须完整重训。该方案使策略动作可真正控制持续更新，避免每个周期都从随机参数开始。

### H. 倾向概率记录

受控 warm-up 在白名单动作中均匀抽样 \(\mu(a\mid s)=1/|A_{pilot}|\)。常规阶段对安全候选动作使用 epsilon-greedy：

\[
\mu(a\mid s)=\epsilon/|A_{safe}(s)|+(1-\epsilon)\mathbf1[a=a_{greedy}(s)].
\]

动作、状态、奖励和实际 propensity 一起落日志。该日志是后续离线评估的必要输入之一，不会单独保证无偏或 DR 有效；还需考虑用户聚类、同期干预和完整 transition 记录。

### 1. 预测器与四任务损失

样本 \(i=(x_i,e_i,t_i)\) 包含曝光时可见上下文、广告/商品和时间。共享编码器 \(h_i=f_\theta(x_i,e_i)\)，输出 CTR 概率 \(p_i^{clk}=\sigma(g_{clk}(h_i))\)、engagement 概率 \(p_i^{eng}=\sigma(g_{eng}(h_i))\)、点击后转化概率 \(q_i=\sigma(g_{conv}(h_i))\)、以及 LTV 条件分布 \(F_i^{LTV}\)。

CTR 标签 \(y_i^{clk}\in\{0,1\}\)，损失为

\[
\ell_{CTR,i}=-y_i^{clk}\log p_i^{clk}-(1-y_i^{clk})\log(1-p_i^{clk}).
\]

CPE 若指 engagement rate，则以业务定义的二元标签使用同一 Bernoulli 交叉熵。若 CPE 指 cost per engagement，则分别预测 \(p_i^{eng}\) 和条件成本 \(\mu_i^c=E[C_i\mid y_i^{eng}=1,x_i]\)，比率为 \(\widehat{CPE}_i=\mu_i^c/p_i^{eng}\)；仅在分母有充分支持时报告，成本头使用 Gamma/Tweedie 似然。不能把成本比率直接当成概率标签。

对点击后 CVR，令 \(c_i\) 为点击指示，\(d_i\) 为点击到转化时间，\(\tau_i\) 为观察随访长度，\(\delta_i=1[d_i\le\tau_i]\)。令 \(F_i(t)=P(d_i\le t\mid conversion,click,x_i)\)，密度为 \(f_i\)。观测似然为

\[
L_i^{delay}=\begin{cases}q_i f_i(d_i),&\delta_i=1,\\(1-q_i)+q_i[1-F_i(\tau_i)],&\delta_i=0,\end{cases}\qquad \ell_{CVR,i}=-\log L_i^{delay}.
\]

因此未成熟曝光不是负例。若只评估固定成熟窗 \(T\)，目标应明确为 \(P(conversion\le T)=q_iF_i(T)\)。删失概率加权可作替代：\(w_i=\min(w_{max},1/\hat G(\tau_i\mid x_i))\)，其中 \(G\) 是未被删失概率，权重模型交叉拟合。主实验应选择显式延迟似然或删失加权之一，避免重复校正。

LTV 定义为固定窗净价值 \(Y_i=\sum_{k=1}^{H}\gamma^{k-1}(Revenue_{ik}-Refund_{ik})\)。令 \(Y_i\sim Tweedie(\mu_i,\phi,p)\)，\(1<p<2\)，\(\log\mu_i=g_{LTV}(h_i)\)，则 \(\ell_{LTV,i}=-\log f_{Tw}(Y_i;\mu_i,\phi,p)\)。只用已经历完整 H 窗的 cohort 计分；未成熟样本不标零。

训练损失为

\[
\mathcal L(\theta;a_t)=\sum_{j\in\{CTR,CVR,CPE,LTV\}}\alpha_{j,t}\frac{\sum_i m_{ij,t}w_{ij,t}\ell_{ij}}{\sum_i m_{ij,t}w_{ij,t}+\epsilon}+\lambda\|\theta\|_2^2.
\]

其中 \(m_{ij,t}\) 表示任务标签可用且成熟，\(w_{ij,t}\) 是预先定义的样本/删失权重，\(\alpha_{j,t}\) 由动作决定且截断至 \([\alpha_{min},\alpha_{max}]\)。

### 2. MDP 状态、动作和奖励

一个决策步为固定运维周期。状态可写为

\[
s_t=[\log(1+n_{j,t}),R_{j,t},ECE_{j,t},\Delta R_{j,t},D_{j,t},\rho_{j,t},ESS_{j,t},C_t,a_{t-1}]_{j=1}^4,
\]

其中 \(n_j\) 是成熟样本量，\(R_j\) 是滚动验证风险，\(D_j\) 是特征/预测漂移（PSI 或 MMD），\(\rho_j\) 是标签成熟率，ESS 是历史动作支持度，\(C_t\) 是资源余量。只用当时可见数据。动作 \(a_t=(u^{cal},u^{replay},u^{update},u^{share},u^{delay})\) 分别控制校准类型、近/旧数据回放档位、更新频率、专家共享档位、延迟标签策略。固定有限动作集合并设置白名单及资源上限。

风险按训练前固定基线归一化；\(\Delta R_{j,t}=(R^{before}_{j,t}-R^{after}_{j,t})/(R^{before}_{j,t}+\epsilon)\)。奖励为

\[
r_t=\sum_j w_j\Delta R_{j,t}-\lambda_{cal}\Delta ECE_t-\lambda_{grp}G_t-\lambda_{cost}K_t-\lambda_{unc}U_t,
\]

其中 \(G_t\) 是预设分群的最差归一化风险退化，\(K_t\) 是算力/延迟成本，\(U_t\) 是延迟/删失估计不确定度惩罚。权重与容忍值只用训练/验证期选定，另报四任务 Pareto 曲线。

目标为

\[
\max_\pi E_\pi[\sum_{t=0}^T\gamma^tr_t],\quad E[K_t]\le B,\quad E[(R_{j,t}-R^{base}_{j,t})_+]\le\epsilon_j\ (\forall j),\quad P(rollback)\le\eta.
\]

这是“预测模型维护”策略，不直接优化曝光或出价。

### 3. 离线策略学习及 DR 安全门

日志记录行为概率 \(\mu(a\mid s)\)、状态、动作、成熟奖励、下一状态和模型版本。按时间/用户切分并交叉拟合。可用 IQL：

\[
L_V=E[|\tau-\mathbf1(\delta<0)|\delta^2],\quad\delta=\min_kQ_k(s,a)-V(s),
\]
\[
L_Q=E[(Q(s,a)-[r+\gamma V(s')])^2].
\]

\(\tau>0.5\) 控制保守程度；动作只从日志有支持的集合中选。有限动作策略可令 \(\pi(a\mid s)\propto\exp(Q(s,a)/T)\)，再屏蔽超资源/低支持动作。若 overlap 或有效样本不足，停止 RL 更新并退回基线策略/上下文 bandit。

候选策略相对基线的序列 doubly robust 估计为

\[
\hat J_{DR}(\pi)=\frac1N\sum_{n=1}^N[\hat V(s_0^n)+\sum_{t=0}^T\gamma^tw_t^n(r_t^n+\gamma\hat V(s_{t+1}^n)-\hat Q(s_t^n,a_t^n))],
\]

其中 \(w_t=\prod_{k=0}^t\pi(a_k\mid s_k)/\mu(a_k\mid s_k)\)，权重截断阈值预先登记。按用户/时间块 bootstrap 得到标准误；安全门要求

\[
LCB(\pi)=\hat J_{DR}(\pi)-z_{1-\alpha}SE_{DR}\ge\hat J_{DR}(\pi_0)-\epsilon,\quad ESS(w)=\frac{(\sum_nw_n)^2}{\sum_nw_n^2}\ge ESS_{min}.
\]

还须逐任务计算风险差置信界；任一头超出退化预算即拒绝。没有 overlap/足够 ESS 时，DR 估值不能解释为安全证据。

### 4. 每周期执行顺序

1. 冻结时间点 t，用截至 t 的数据计算状态。
2. 剔除超资源预算、无历史支持或不在白名单内的动作。
3. 按基线或离线策略选择动作，记录 propensity。
4. 执行回放、增量训练、专家路由与校准；记录快照哈希、配置和模型版本。
5. 在未来时间窗评估：CVR 用延迟似然/成熟 cohort，LTV 用完整 H 窗 cohort。
6. 标签未成熟或样本不足时延后结算；计算四头风险、ECE、分群退化、成本和奖励。
7. 将成熟转移加入日志，周期性重训策略；用 DR、ESS 和逐任务安全门对比基线。
8. 通过门槛后依序 shadow、canary、扩流；触发任一头的预登记退化阈值则回滚。

待数据确定的参数包括 H、延迟分布族、成熟窗、删失权重截断、动作档位、奖励权重、ESS 下限、IQL expectile、策略温度、canary 流量及回滚阈值。不得在最终测试时间段调参。

## 伪代码

```text
初始化预测器 f、基线策略 π0、动作日志
每周期 t:
  s_t ← 当前可见的漂移、误差、成熟度、资源与动作支持度
  A_safe ← 满足资源预算且历史支持充分的动作
  a_t ← π0 或离线策略在 A_safe 内选择（先 shadow/canary）
  执行动作更新/校准 f；记录 propensity、模型版本及数据快照
  等标签成熟；校正删失并计算四头验证损失、校准、分群风险
  r_t ← 风险改善 − 资源成本；超过阈值则回滚
  用成熟转移更新保守策略；DR 下界通过后发布
```

## 实验门槛

基线：固定周期训练、漂移阈值触发、在线校准、RMTL 式动态损失权重、contextual bandit、保守 offline RL（IQL/CQL）；相同数据可见性与训练预算。

至少两个公开数据集，或可复现实验数据加线上数据；严格时间切分，查用户/广告主/时间泄漏；CVR/LTV 使用成熟队列。公开动作、奖励、截断、超参与随机种子。指标：CTR/CVR/CPE 的 AUC（辅助）、log loss、Brier、ECE；CPE 比率另报绝对/相对误差及分母支持；LTV 报 MAE、RMSE、Tweedie deviance、区间覆盖；系统报四头均值与最差分群、成本、DR policy value、回滚率。可行时做预注册 A/B。

消融：去成熟度/删失校正、去 DR 安全门、RL 换规则/bandit、去校准动作、固定共享结构、移除任务头；改变延迟比例、漂移速度、动作支持及奖励权重。

## 可证伪贡献与限制

1. 定义预测器维护动作 MDP 与延迟奖励估计，并界定退回 bandit 的条件。
2. 提出支持度约束 + DR 置信下界的离线安全动作筛选，以覆盖率和误差检验。
3. 在时间外推/成熟标签协议下检验四头风险是否改善，及最差群体是否退化。

当前没有实验结果，不能声称已提升准确率或已达到顶会录用标准。若四头不能同时改善，应报告 Pareto 权衡或收窄到证据最强的任务。

## 初步文献

- Liu et al., *Multi-Task Recommendations with Reinforcement Learning*, WWW 2023：[ACM DOI](https://doi.org/10.1145/3543507.3583467)
- Cheng, Zhao, Xu, *Learning Personalized Ad Impact via Contextual Reinforcement Learning under Delayed Rewards*, NeurIPS 2025：[NeurIPS 论文页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ce5f18eba5e5e9c7c166062300c677c3-Abstract-Conference.html)
- Gu et al., *Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems*, NeurIPS 2022：[论文页](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a7f90da65dd41d699d00e95700e6fa1e-Abstract.html)
- Su et al., *Cross-Domain Adaptive Learning for Online Advertisement Customer Lifetime Value Prediction*, AAAI 2023：[AAAI 论文页](https://ojs.aaai.org/index.php/AAAI/article/view/25583)
- Zhang et al., *An Attention-based Model for Conversion Rate Prediction with Delayed Feedback via Post-click Calibration*, IJCAI 2020：[IJCAI 论文页](https://www.ijcai.org/Proceedings/2020/487)
- *A Deep Probabilistic Model for Customer Lifetime Value Prediction*, Google Research/KDD 2019：[Google Research](https://research.google/pubs/a-deep-probabilistic-model-for-customer-lifetime-value-prediction/)



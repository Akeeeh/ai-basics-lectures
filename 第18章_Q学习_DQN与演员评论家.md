# 第18章 Q学习、DQN与演员评论家

> 本章用途：第16–17章把强化学习写成了 MDP，也演示了"已知模型时怎么用 Bellman 方程迭代出 V"。但真实问题里模型往往未知、状态多到列不完，那该怎么办？本章给三条路：不靠模型、走一步就能学的 Q学习（Q-learning）；把 Q 表换成神经网络的 DQN；把"决定动作"和"评价动作"拆成两个网络的演员评论家（actor-critic）。
>
> 2324 真题 Q2(a)(iii) 那 5 分（actor 1 分 + critic 1 分 + 组合动机 3 分）在第八节写成可直接背的答题卡。

## 一、TD 的直觉：走一步就能改一次估值

第16–17章的核心是 Bellman 期望方程，它把一个状态的价值拆成两块：**这一步拿到的奖励**，加上**打折之后的下一状态价值**：

$$
V(s)=\mathbb{E}\left[r+\gamma V(s')\mid s\right]
$$

这个式子不只是"价值的一条性质"，它同时是一条**可以立刻执行的学习规则**。右边需要 $V(s')$，而我们手上正好有一个（可能还很烂）的估计值，那就拿它当真值用——**用"即时奖励 + 下一状态当前的估值"当这次的目标，把 $V(s)$ 朝它挪一小步。**

两个名字要记住：

- **时序差分目标（temporal difference target，TD 目标）**：$y=r+\gamma\hat{V}(s')$。它由"真实拿到的一步奖励"和"自己估出来的未来"拼成，所以是半真半估。
- **时序差分误差（TD error）**：$\delta=y-\hat{V}(s)$。目标比旧估计高出多少，就朝那个方向更新多少：$\hat{V}(s)\leftarrow\hat{V}(s)+\alpha\delta$。

**为什么这个想法值钱。** 如果非要等一整局跑完、把沿途奖励加起来再回头更新，那么一局多长就得等多久才能改一次参数；TD 只用一步转移 $(s,r,s')$ 就能改一次。对"一步走错就死"或者"一局几千步"的任务，这是能不能训出来的差别。用估计去更新估计这种做法叫**自举（bootstrapping）**——它让学习不必等到终点。

对齐一下 Q学习：把 $V$ 换成 $Q$、把"下一状态的价值"换成"下一状态里最好的那个动作的价值"，就是下一节的更新式。

【课件未覆盖，补充说明】课件第 35 页只给了 Bellman 方程，第 45 页直接给出 Q学习的更新式，**没有出现"时序差分""TD 目标""TD 误差""自举"这几个名字**，也没讲蒙特卡洛方法。答题时写式子加一句解释即可，不必硬套术语。

## 二、Q学习：一张表，每个格子存"这个状态做这个动作值多少"

先回到 Q 值的定义（课件第 33 页）：在状态 $s$ 采取动作 $a$、此后按策略 $\pi$ 走，期望拿到的累计折扣奖励

$$
Q^{\pi}(s,a)=\mathbb{E}\left[\sum_{t\ge 0}\gamma^{t}r_{t+1}\;\middle|\;s_t=s,\ a_t=a,\ \pi\right]
$$

它和 $V^{\pi}(s)$ 只差一个"动作"：$V$ 评价"待在这个状态好不好"，$Q$ 评价"做这个动作好不好"。多出来的这一维很关键——**知道 $Q$ 就不需要转移概率也能选动作**，选最大的那个就行。

**Q 表（Q-table）** 是最朴素的存法：行是状态、列是动作，格子写 $Q(s,a)$。2×2 格子世界、两个动作就是 $4\times2=8$ 个数；每个状态 4 个动作就是 16 个。整张表就是智能体对"该怎么走"的全部认知。

**更新式**（课件第 45 页算法、第 49 页算例）：

$$
Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]
$$

课件伪代码写的是带下标的版本 $Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\left(R_{t+1}+\gamma\max_{a}Q(S_{t+1},a)-Q(S_t,A_t)\right)$，两者完全等价，只是省略了时间下标。逐项拆开：

| 符号 | 名字 | 在算什么 | 取值与直觉 |
|---|---|---|---|
| $Q(s,a)$ | 当前估计 | 要被修正的旧值，出现在等号两边 | 初始化为 0 也行，反正会被改 |
| $\alpha$ | 学习率（learning rate） | 新信息占多大比重 | $(0,1]$。$\alpha=1$ 直接用目标覆盖旧值，$\alpha\to0$ 几乎不学 |
| $r$ | 即时奖励（immediate reward） | 执行 $a$ 后环境当场给的反馈 | 可为负；课件奶酪例子里是 $+1/+10/-10$ |
| $\gamma$ | 折扣因子（discount factor） | 未来奖励打几折 | $[0,1]$。越小越短视，越大越看重长远（它的必要性见第16章） |
| $\max_{a'}Q(s',a')$ | 下一状态的最优估值 | "到了 $s'$ 之后按最好的动作走，未来大概值多少" | 这就是 Q学习"贪心"的地方 |
| $r+\gamma\max_{a'}Q(s',a')$ | **TD 目标** | 这一步的回报 + 打折后的未来 | 整套算法的"靶子" |
| 方括号整体 | **TD 误差** | 靶子比旧估计高多少 | 正数往上调，负数往下调；为 0 就不动 |

一句话读出来：**"这个动作原来值 $Q$；实际走一步拿到 $r$、落到未来值 $\max Q(s',\cdot)$ 的状态，那它应该值 $r+\gamma\max Q$，我只朝新目标挪 $\alpha$ 那么多。"**

注意 $\max$ 的含义：更新时假设"以后每步都选最好的动作"，所以 Q学习学的是**最优动作价值 $Q^{*}$**，而不是"当下这套带探索的策略值多少"。这个假设正是它 off-policy 的根源。

**off-policy（异策略）：行为策略和目标策略可以不是同一个。** 课件第 42 页的定义很干净：**off-policy RL 从与当前所遵循策略不同的策略中学习**（learns from a different policy than the one the agent is currently following）。放到 Q学习里就是两个角色：

- **行为策略（behaviour policy）**：真正在环境里选动作的那个，即 $\epsilon$-greedy，带随机探索。
- **目标策略（target policy）**：更新式里 $\max_{a'}$ 所代表的那一个，纯贪心。

差别只有一处：行为策略偶尔乱走，目标策略永远选最好。**正因为这一点，Q学习是 off-policy 的**——它一边乱走收集数据，一边学"如果以后不乱走该怎么走"。两个实际好处：① 探索的随机动作不会污染"我要学的那个策略"，试错没有代价；② **旧数据、甚至别人的数据都能拿来学**——经验回放能成立就靠这一条，on-policy 方法里旧数据一过时就作废。

## 三、ε-greedy：不试，就永远不知道

永远选 $Q$ 最大的动作，会卡死在一个很隐蔽的地方：**没被选过的动作，$Q$ 永远停在初始值。** 初始全 0 时所有动作并列第一，打破平局的方式（比如永远选第一个）让其余动作永远得不到尝试；真正的好动作排在后面就永远发现不了。这不是"学得慢"，是"学错了还自认为最优"。

**$\epsilon$-greedy** 用一行规则解决：以概率 $\epsilon$ 在所有动作里**均匀随机**选一个（探索，exploration），以概率 $1-\epsilon$ 选当前 $Q$ 最大的那个（利用，exploitation）。

- $\epsilon=0.1$：每 10 步大约 1 步乱走、9 步贪心；跑 5000 步约有 500 步探索。
- $\epsilon=0$：退化成纯贪心，上面那个卡死问题立刻回来。
- $\epsilon=1$：完全随机，等于没在学。

**$\epsilon$ 要随训练衰减。** 课件第 45 页把衰减序列写成 GLIE $\{\epsilon_i\}$，第 $i$ 个回合用 $\epsilon_i$，随 $i$ 递减。理由很直白：训练初期 $Q$ 全错，需要多试；后期 $Q$ 大致可信，再乱走就是浪费步数。常见做法是从 $1.0$ 线性降到 $0.05$ 左右。【课件未覆盖，补充说明】GLIE 全称是"greedy in the limit with infinite exploration"，课件只给了记号；不必背名字，记住"$\epsilon$ 随训练减小、最后趋于贪心"即可。

这就是**探索与利用的权衡（exploration–exploitation trade-off）**，$\epsilon$ 衰减就是它的直接体现。

课件第 44 页的老鼠例子把参数给全了：$\alpha=0.1$、$\gamma=0.99$；奖励是走到没奶酪的格子 $+0$、超过五步 $+0$、小奶酪 $+1$、大堆奶酪 $+10$、毒药 $-10$。目标是在右下角吃奶酪、避开毒药。这套设定下一节直接用来算。

## 四、手算：2×2 格子世界里的三步更新

把课件的格子世界（第 30 页：四个动作、每走一步给负奖励）缩成 2×2，只为把数字算干净。设定如下：

| 项 | 设定 |
|---|---|
| 状态 | S1（左上，起点）、S2（右上）、S3（左下）、S4（右下，终点） |
| 动作 | 右（R）、下（D）；越界的动作不可选 |
| 奖励 | 进入 S4 得 $+1$ 并结束；其余每次转移得 $0$ |
| 超参 | $\alpha=0.5$，$\gamma=0.9$ |
| 初值 | 所有 $Q(s,a)=0$；终点的 $Q$ 恒记为 $0$ |

|  | 左列 | 右列 |
|---|---|---|
| 上行 | S1（起点） | S2 |
| 下行 | S3 | S4（终点，+1） |

**第 1 步：从 S1 选"右"，到 S2，$r=0$。**

$$
Q(S1,R)\leftarrow 0+0.5\times\left[0+0.9\times\max\{Q(S2,R),Q(S2,D)\}-0\right]
=0.5\times[0+0.9\times0]=0
$$

下一状态还没有任何价值，目标就是 0，更新完仍是 0。这一步学了但没学到东西：信息还没传回来。

**第 2 步：从 S2 选"下"，进入终点 S4，$r=+1$，回合结束。** 终点之后没有动作，$\max$ 项按 0 处理：

$$
Q(S2,D)\leftarrow 0+0.5\times[1+0.9\times0-0]=0.5
$$

**第 3 步：新回合再从 S1 选"右"，到 S2，$r=0$。** 这次 $\max\{Q(S2,R),Q(S2,D)\}=\max\{0,0.5\}=0.5$：

$$
Q(S1,R)\leftarrow 0+0.5\times[0+0.9\times0.5-0]=0.5\times0.45=0.225
$$

**看这三步发生了什么。** 同一个转移、同样的奖励，第 3 步的目标从 $0$ 变成 $0.45$，只因为下一状态的值从 $0$ 变成了 $0.5$。这就是 TD 的信息回传：终点的 $+1$ 先把 $Q(S2,D)$ 顶到 $0.5$，下一步才轮到 $Q(S1,R)$ 上涨。价值就是这样一格一格往回渗的。

再做一次同样的转移：$Q(S1,R)\leftarrow0.225+0.5\times[0.45-0.225]=0.3375$，继续逼近 $0.45$。$\alpha$ 越小，每步挪得越少、逼近越慢；$\alpha=1$ 时一次就到目标值。

**再对一遍课件的原始算例**（第 49 页，$\alpha=0.1$、$\gamma=0.99$、初始 $Q=0$、向右吃到小奶酪 $r=+1$）：

$$
Q[\text{初始状态},\text{向右}]\leftarrow 0+0.1\times[1+0.99\times0-0]=0.1
$$

数字不同、结构完全一样：$0.1$ 就是"目标 1 减去旧值 0，再乘 $\alpha$"。

**考场模板：给一步转移，算 Q 更新。** 题干通常长这样："Given a transition $(s,a,r,s')$ and the current Q-values …, perform one Q-learning update with $\alpha=…$, $\gamma=…$." 按四步写，步骤分和结果分都能拿：

1. **抄旧值**：$Q(s,a)=\text{?}$（题里给了就照抄）。
2. **算 TD 目标**：$y=r+\gamma\max_{a'}Q(s',a')$。把 $s'$ 那一行所有动作的 $Q$ 列出来，取最大再乘 $\gamma$，加 $r$。**若 $s'$ 是终止状态，$\max$ 项直接取 0**，目标就是 $y=r$。
3. **算 TD 误差**：$\delta=y-Q(s,a)$。
4. **更新**：$Q(s,a)\leftarrow Q(s,a)+\alpha\delta$。

两个自检：① $\alpha=1$ 时新值必须等于目标 $y$；② 新值相对旧值的移动方向必须与 $\delta$ 的符号一致（$\delta>0$ 变大，$\delta<0$ 变小）。这两条能挡掉绝大多数算术错。

## 五、Q表的天花板：状态一多就存不下

表格法要求**状态能枚举**、且**每个状态被访问足够多次**，真实任务两条都不满足。

课件第 51 页说得很直接：状态很多（比如 Atari 游戏的**每一帧**）甚至连续时，**不可能把所有状态-动作对列进 Q 表**。算量级就明白：画面即使压到 84×84 灰度也有 7056 个像素，每个像素若干灰度级，组合数是天文数字；机器人关节角度是实数，状态直接无限多。表格连"开表"都做不到，更别说每个格子要访问多少次才估得准。

出路是**函数逼近（function approximation）**。课件第 43 页给的写法是

$$
Q(s,a\mid\omega)\approx Q^{*}(s,a)
$$

$\omega$ 是函数（权重）的参数。输入状态 $s$（有的写法把 $a$ 也作为输入），输出一个 $Q$ 值；参数个数固定，跟状态数无关。好处是**泛化**：见过 $s$ 附近的状态，就能对没见过的 $s$ 给出合理猜测，而不是"没访问过就是初始值"。

课件第 43 页说 Q学习"用函数逼近器估计 Q 函数"，第 46 页却让你"初始化 Q 表"，这并不矛盾：**Q 表就是最简单的函数逼近器**，每个 $(s,a)$ 一个独立参数，查表就是"计算"。DQN 只是把这个逼近器换成了神经网络。

## 六、DQN：Q学习 + 深度网络 + 两个稳定技巧

**深度 Q 网络（Deep Q-Network，DQN）** 一句话：函数逼近器取深度神经网络，就是 DQN（课件第 50 页）。它让 Q学习能扩展到"状态数无法枚举"的领域（第 51 页）。

**网络长什么样**（课件第 53–56 页，Atari 版）：

| 部位 | 设定 | 说明 |
|---|---|---|
| 输入 | $84\times84\times4$ | 最近 4 帧画面堆叠，经 RGB→灰度、降采样、裁剪 |
| 隐藏层 | 全连接，256 个单元 | 提特征 |
| 输出 | 每个动作一个 $Q$ 值（4 维输出对应 4 个动作） | Atari 各游戏动作数 4–18 不等 |

【课件未覆盖，补充说明】堆 4 帧是因为单帧看不出运动方向，4 帧含位移才有速度信息；课件没解释原因。

**怎么训**：把更新式写成回归问题。对从缓冲区抽到的一条 $(s,a,r,s')$，目标值

$$
y=r+\gamma\max_{a'}\hat{Q}(s',a'\mid\omega^{-})
$$

损失是预测与目标的平方误差，用随机梯度下降（SGD）更新 $\omega$：

$$
L(\omega)=\mathbb{E}_{(s,a,r,s')\sim D}\left[\left(y-Q(s,a;\omega)\right)^{2}\right]
$$

（第 43、51 页用 $\omega$ 表示权重，第 59 页伪代码改用 $\theta$、目标网络 $\theta^{-}$，是同一件事。）

**但直接这么训会崩，所以要两个技巧，它们解决两个不同的问题，不能互相替代。**

**技巧一：经验回放（experience replay）。** 做法（第 57 页）：把每条转移 $(s,a,r,s')$ 存进**回放缓冲区（replay buffer）**$D$（容量 $N$），训练时从 $D$ 里**随机抽一小批（minibatch）**，而不是按产生顺序一条条用。为什么需要：

1. **打散相关性。** 相邻帧几乎一模一样，按顺序取连续样本等于反复学同一个东西，样本高度相关、违反独立同分布假设，梯度会有偏、参数会被最近几帧带跑。
2. **样本复用。** 一条昂贵的经验（真机跑一步、游戏跑一帧）可以被抽中很多次，样本效率成倍提高；表格法里一条经验用完就丢。
3. **削弱"最近经验"的支配。** 旧经验与新经验机会均等，不会因为最近老摔进坑里就把网络带偏。

**技巧二：目标网络（target network / fixed Q-target）。** 做法（第 58–59 页）：另建一个结构相同、参数为 $\omega^{-}$ 的网络 $\hat{Q}$，**只用它算目标 $y$**；被更新的是 $Q(\cdot;\omega)$。每隔 $C$ 步才把 $\omega$ 复制给 $\omega^{-}$（伪代码 "Every $C$ steps reset $\hat{Q}=Q$"），也就是**算目标的那套权重在一段时间内是冻结的**。

**为什么需要**：目标里含有网络自己的输出。若目标与预测共用一套权重，每次梯度下降在改预测的同时也挪了靶子——最小化 $(y-Q)^2$ 变成追一个跟着自己跑的目标，容易振荡甚至发散。冻结 $C$ 步就是让靶子静止一段时间，把"追移动目标"切成一段段稳定回归。

**一句话对照**：经验回放治的是**数据不像独立同分布**，目标网络治的是**目标不稳定**。答题时把这两句因果关系写出来，比只写名词多拿分。

**伪代码骨架**（第 59 页）：初始化 $D$ 与两个网络 → 每步 $\epsilon$-greedy 选动作、存转移 → 从 $D$ 抽 minibatch 算 $y_j$（终止步只取 $r_j$）→ 梯度下降 → 每 $C$ 步同步目标网络。

**它在 Atari 上的意义**：输入是**原始像素**而非人工特征，输出直接是每个手柄动作的价值，同一套结构换个输出维度就能套到不同游戏上——这证明深度 RL 能在"状态空间无法枚举"的领域端到端学出策略，即第 51 页说的 "scale up to extremely large domains"。【课件未覆盖，补充说明】课件只引了 Mnih et al. (NIPS 2013; Nature 2015)，没给战绩；公开结果是 Nature 2015 版测了 49 个游戏、多数达到或超过人类水平。答题写"原始像素 + 同一架构跨游戏 + 可扩展到巨大状态空间"最稳，不必报数字。

## 七、策略梯度（policy gradient）：不估价值，直接学策略

Q学习是"先学价值，再隐式取 argmax"。动作空间连续、或状态动作维度很高时，这条路会断。课件第 67 页的例子很具体：机器人抓取的状态和动作都是高维的，**不可能精确学到每个状态-动作对的值**，因为枚举不完。于是换路——**基于策略的方法（policy-based）直接学策略**，从一族策略里找最好的。

形式化（第 68 页）：先定义一族参数化策略

$$
\Pi=\left\{\pi_{\theta},\ \theta\in\mathbb{R}^{m}\right\}
$$

每个策略用折扣累计奖励的期望来评价，这就是目标函数

$$
J(\theta)=\mathbb{E}\left[\sum_{t\ge0}\gamma^{t}r_{t}\ \middle|\ \pi_{\theta}\right],
\qquad
\theta^{*}=\arg\max_{\theta}J(\theta)
$$

然后**对策略参数做梯度上升**：跑一批轨迹，哪些动作后面跟着高回报就提高其概率，回报低的压低。

**输出形式**：离散动作输出每个动作的概率（softmax 后选一个）；连续动作输出动作分布的参数（如高斯均值与方差）再采样。【课件未覆盖，补充说明】后半句是连续控制的标准做法，课件只说了"能处理连续动作空间"（第 41 页）。

**优缺点**（课件第 41 页原话）：优点是**能处理连续动作空间**、在真实环境中**更容易收敛**；缺点是**需要更多训练数据**（直接学策略、没有价值函数帮忙），而且**常常收敛到局部最优**。

**问题在哪**：$J$ 只能靠采样估计，一条轨迹的累计回报随机性极大——同一策略跑两局分数可能差一倍。拿这种高方差信号调参数，方向噪声大、学得慢也不稳，正好由下一节的 critic 来补。

## 八、Actor-Critic：一个做决定，一个打分

**演员评论家（actor-critic）** 是"基于价值"和"基于策略"的合体（课件第 69–70 页）。

- **演员（actor）**：策略网络。输入状态，输出动作或动作概率，**它学的是策略 $\pi(a\mid s)$**，用策略梯度更新。它只管"怎么做"。
- **评论家（critic）**：价值网络。输入状态（或状态-动作对），输出 $V(s)$ 或 $Q(s,a)$，**它学的是价值函数**，用 TD 误差更新。它只管"这个动作在这个状态下有多好"。

**两者怎么接上**：actor 按 critic 的评价调整动作概率——TD 误差为正就提高该动作的概率，为负就压低。于是 critic 的评价值取代了策略梯度里那条高方差的整回合回报，成了 actor 的更新信号。

**课件的动机原话**（第 70 页）：这种组合让智能体**同时从策略和价值函数两个角度学习，充分利用两类方法各自的优点**。

**2324 Q2(a)(iii)：5 分答题卡。** 原题（`往年题_2324期末试卷B.pdf` 第 6 页）："The actor-critic architecture is a popular RL approach, please give the functionalities of actor and critic, and explain the main idea of this architecture."（5 marks）

评分方案（答案第 3–4 页）是 **actor 1 分 + critic 1 分 + 组合动机 3 分（any reasonable explanation）**。所以结构必须是"两句定义 + 三条动机"，每条动机都是**一句结论 + 一句为什么**：

| 得分点 | 写什么（考场英文照抄） |
|---|---|
| 1 分 · Actor | **The actor is the policy network: it decides which action to take in a given state**, outputting an action or a probability distribution over actions, and it is updated by policy gradient. |
| 1 分 · Critic | **The critic is the value network: it estimates the value function $V(s)$ or $Q(s,a)$ and evaluates how good the action taken in that state is**, providing the learning signal for the actor. |
| 3 分 · 动机 ①（降方差） | **It reduces the variance of the policy-gradient signal.** A pure policy gradient uses the whole-episode return, which is very noisy; the critic supplies a value baseline / advantage, so the actor learns from "how much better than expected" rather than from the raw return. |
| 3 分 · 动机 ②（连续动作） | **It can handle continuous and high-dimensional action spaces.** Value-based methods need $\max_{a'}Q(s',a')$, which cannot be enumerated over continuous actions; the actor outputs the action directly and the critic only evaluates it. |
| 3 分 · 动机 ③（更稳定的梯度） | **The critic provides a more stable, finer-grained gradient signal.** The TD error gives a learning signal at every step instead of waiting for the episode to end, and the value function compresses the long-term return into one number, so the update direction is steadier. |

**背诵版（三条动机，考场上按编号写）**

> 1. Lower variance: the critic replaces the noisy Monte-Carlo return with a value-based baseline/advantage, so the policy gradient has much smaller variance and converges more stably.
> 2. Continuous actions: the actor outputs actions directly, so no $\max$ over actions is needed — this is exactly where value-based methods fail.
> 3. Stabler gradient: the critic delivers a TD-error signal at every step and compresses the long-term return into a scalar value, giving the actor a smoother update direction.

**四个易错点。** ① **别把两个角色说反**——actor 选动作、critic 评价值，写反了两个定义分全丢。② 三条动机**每条都要有"为什么"**，只列名词拿不满 "any reasonable explanation" 的 3 分。③ 别写"actor-critic 不需要价值函数"——它恰恰需要一个 critic 网络。④ 别把 actor 说成"输出 Q 值"：actor 输出动作或动作概率，输出 Q 值的是 critic。

## 九、三类方法放一张表

| | 基于价值（value-based） | 基于策略（policy-based） | 演员评论家（actor-critic） |
|---|---|---|---|
| 学什么 | 价值函数 $Q(s,a)$ 或 $V(s)$ | 策略 $\pi_\theta(a\mid s)$ | 两个都学：策略 + 价值 |
| 策略从哪来 | 隐式的：$\arg\max_a Q(s,a)$ | 显式的：网络直接输出 | 显式的 actor + critic 打分 |
| 更新信号 | TD 误差（对 $Q$ 做回归） | 策略梯度（采样回报） | 策略梯度 × critic 的评价值 |
| 动作空间 | 只能离散、且动作数不多 | 离散、连续都行 | 离散、连续都行 |
| 优点 | 找最优策略高效、样本效率高（第 41 页） | 能处理连续动作、真实环境更易收敛（第 41 页） | 兼顾两者：方差低、能处理连续动作 |
| 缺点 | 处理不了连续动作空间、对超参敏感（第 41 页） | 需要更多数据、易收敛到局部最优（第 41 页） | 两个网络要一起调，实现和调参更复杂 |
| 代表 | Q学习、DQN | 策略梯度 | 策略网络 + 价值网络的组合 |

三者是一条递进线：value-based 先学"每个动作值多少"再取最大；policy-based 跳过估值直接学策略；actor-critic 把估值请回来当教练、不让它做决定。**DQN 属于第一列**，别和 actor-critic 混为一谈。

## 十、应用：课件里的场景

课件第 72–75 页的四个四要素例子（适合当填空题素材）：

| 任务 | 目标 | 状态 | 动作 | 奖励 |
|---|---|---|---|---|
| Atari 游戏 | 拿最高分通关 | 游戏画面的原始像素 | 手柄操作（左/右/上/下） | 每步分数的增减 |
| Cart-Pole 平衡杆 | 让杆立在移动小车上 | 角度、角速度、位置、水平速度 | 施加在小车上的水平力 | 杆每保持直立一步 $+1$ |
| MuJoCo 机器人 | 让机器人向前走 | 各关节的角度与位置 | 施加在关节上的力矩 | 每成功移动一步 $+1$ |
| 围棋 | 赢棋 | 所有棋子的位置 | 下一手落子位置 | 终局赢 $1$，否则 $0$ |

其余场景按领域记（第 76–79 页）：

- **自动驾驶与工业**：轨迹优化、运动规划、控制器优化，学泊车/变道/超车（AWS DeepRacer 用它训练赛车）；机器人高效安全地作业，DeepMind 用 RL 给 Google 数据中心降温。
- **金融、贸易、推荐、NLP 与医疗**：做买/卖/持决策（IBM 有基于 RL 的交易平台）、贸易金融流程自动化；新闻推荐用 RL 追踪用户偏好，Facebook 的 Horizon 平台优化大规模系统；问答、摘要、机器翻译；治疗方案、动态治疗方案（dynamic treatment regimes）与辅助诊断。
- **游戏与机器人**：AlphaGo Zero 自对弈学会围棋，多智能体 RL 做实时竞价，QT-Opt 让机器人抓取没见过的物体。

共同结构就是第16章的五元组：**状态是"现在看到什么"，动作是"能做什么"，奖励是"做对了给什么分"，目标是"把累计折扣奖励最大化"**。答题先报四要素，再补"因此可建模成 MDP"。

## 查阅

### 关键术语

| 术语 | 中文 | 一句话解释 |
|---|---|---|
| Temporal difference (TD) | 时序差分 | 用"即时奖励 + 下一状态估值"当目标，走一步就能更新一次 |
| TD target | TD 目标 | $y=r+\gamma\max_{a'}Q(s',a')$，更新时要逼近的那个数 |
| TD error | TD 误差 | $y-Q(s,a)$，目标与旧估计之差，决定更新方向与幅度 |
| Bootstrapping | 自举 | 用当前的估计值去构造更新目标，不必等回合结束 |
| Q-learning | Q学习 | 用 TD 误差更新 $Q(s,a)$、对下一状态取 $\max$ 的 off-policy 算法 |
| Q-table | Q表 | 行是状态、列是动作、格子里存 $Q(s,a)$ 的表格 |
| Off-policy | 异策略 | 行为策略与目标策略可以不同（Q学习就是） |
| Behaviour / target policy | 行为策略／目标策略 | 实际选动作用的策略／被学习、被评估的那个策略 |
| $\epsilon$-greedy | $\epsilon$-贪心 | 以 $\epsilon$ 概率随机探索、否则选当前最优 |
| GLIE | 极限贪心无限探索 | 让 $\epsilon$ 随回合衰减到 0 的序列，保证既探索又收敛 |
| Function approximation | 函数逼近 | 用带参数的函数 $Q(s,a\mid\omega)$ 代替整张表，以泛化到没见过的状态 |
| Deep Q-Network (DQN) | 深度Q网络 | 用深度神经网络逼近 $Q$ 的 Q学习 |
| Experience replay | 经验回放 | 把转移存进缓冲区、训练时随机抽样，打散相关性并复用样本 |
| Replay buffer | 回放缓冲区 | 存 $(s,a,r,s')$ 的数据集 $D$，容量 $N$ |
| Target network | 目标网络 | 另一套冻结若干步的权重 $\omega^{-}$，只用来算 TD 目标，稳定训练 |
| Policy gradient | 策略梯度 | 直接对策略参数做梯度上升，让高回报动作更可能被选中 |
| Actor / Critic | 演员／评论家 | 学策略、决定动作的网络／学价值、评价动作好坏的网络 |
| Actor-critic | 演员评论家 | 用 critic 的评价值给 actor 提供更新信号的架构 |

### 考点

- 高：**Q学习更新式与一步手算。** 2324 Q2 的计算传统很强，Q 更新很可能以"给一步转移算新 Q"出现。按第四节的四步模板写：抄旧值 → 算 $r+\gamma\max Q(s',\cdot)$（终止状态取 0）→ 算误差 → 乘 $\alpha$ 加上去。公式本身值 1–2 分，代入过程值分更多，别只写答案。
- 高：**2324 Q2(a)(iii) 的 actor/critic 5 分。** 结构固定为 1+1+3：actor 定义一句、critic 定义一句、组合动机三条（降方差、能处理连续动作、critic 给更稳定的梯度信号）。背第八节的表，每条动机都要带"为什么"，否则 3 分拿不满。
- 高：**DQN 为什么需要经验回放和目标网络。** 这题几乎必以 "Explain why…" 形式出现。经验回放：打散样本相关性 + 复用样本 + 防止最近经验主导；目标网络：避免"靶子跟着自己跑"导致振荡发散。两句因果，各 2 分。
- 中：**off-policy 的定义与 Q学习为什么是 off-policy。** 定义照课件第 42 页；理由要落到"行为策略是 $\epsilon$-greedy 带探索，目标策略是 $\max$ 的纯贪心，两者不同"。再补一句好处：旧数据可复用，这正是经验回放的前提。
- 中：**三类方法的对比与各自缺点。** 尤其"value-based 处理不了连续动作空间"和"policy-based 需要更多数据、易陷局部最优"这两条，是 actor-critic 存在的理由，也是简答题的高频落点。
- 低：**RL 应用的四要素。** 课件给了 Atari、Cart-Pole、MuJoCo、围棋四个完整例子，可能要求"举一例并写出 state/action/reward"。记住结构（看到什么/能做什么/给多少分）比记具体数字有用。

### 小测

**1.** 已知 $Q(s,a)=0.2$，执行 $a$ 后得到 $r=1$、进入 $s'$；$s'$ 下三个动作的当前估值为 $0.6$、$0.4$、$0.1$。取 $\alpha=0.5$、$\gamma=0.9$，做一次 Q学习更新。

<details><summary>答案</summary>
先算目标：$\max_{a'}Q(s',a')=0.6$，所以 $y=1+0.9\times0.6=1+0.54=1.54$。
再算误差：$\delta=1.54-0.2=1.34$。
更新：$Q(s,a)\leftarrow0.2+0.5\times1.34=0.2+0.67=0.87$。
自检：$\delta>0$，新值 $0.87>0.2$，方向正确。
</details>

**2.** Q学习里的"行为策略"和"目标策略"分别指什么？为什么说 Q学习是 off-policy 的？这个性质带来什么实际好处？

<details><summary>答案</summary>
行为策略是智能体在环境中实际用来选动作的策略，即带随机探索的 $\epsilon$-greedy；目标策略是更新式里 $\max_{a'}Q(s',a')$ 所代表的那个策略，即纯贪心策略。两者不是同一个策略——一边乱走收集数据，一边学"如果不乱走该怎么做"——所以 Q学习是 off-policy（课件第 42 页：从与当前所遵循策略不同的策略中学习）。实际好处有两条：① 探索时的随机动作不会污染要学的策略，试错没有"学坏"的代价；② 旧数据、别人产生的数据都能拿来学，这正是经验回放能成立的前提（on-policy 方法里旧策略的数据一过时就作废）。
</details>

**3.** DQN 同时用了经验回放和目标网络。它们各自解决什么问题？如果只保留经验回放、去掉目标网络，会发生什么？

<details><summary>答案</summary>
经验回放解决**数据相关性**问题：连续采样得到的转移高度相关（相邻帧几乎一样），违反独立同分布假设，梯度有偏；把转移存进缓冲区再随机抽 minibatch，能打散相关性、复用昂贵样本、避免最近经验主导参数。目标网络解决**目标不稳定**问题：TD 目标 $y=r+\gamma\max\hat{Q}(s',a';\omega^{-})$ 里含有网络自己的输出，若与预测共用一套权重，每次梯度下降都会同时移动靶子，最小化 $(y-Q)^2$ 变成追移动目标，容易振荡甚至发散；用一套冻结 $C$ 步的权重 $\omega^{-}$ 算目标，靶子在短期内静止，回归才稳。若去掉目标网络，训练会明显不稳定：损失震荡、Q 值可能发散，收敛变慢甚至训崩。
</details>

**4.** 用 5 分题的标准回答：actor 和 critic 各自的功能是什么？actor-critic 的主要思想是什么？

<details><summary>答案</summary>
Actor（1 分）：策略网络，决定在给定状态下采取哪个动作，输出动作或动作概率，用策略梯度更新。Critic（1 分）：价值网络，估计价值函数 $V(s)$ 或 $Q(s,a)$，评价在该状态下所采取动作的好坏，并把这一评价作为 actor 的更新信号。主要思想（3 分，三条各一句）：① 它把基于策略和基于价值两类方法结合起来，同时从策略和价值两个角度学习；② critic 用价值基线/优势替代高方差的整回合回报，降低策略梯度的方差、收敛更稳；③ actor 直接输出动作，不需要在动作上取 $\max$，因此能处理连续与高维动作空间，而 critic 逐步给出的 TD 误差又让更新信号更细、更稳定。
</details>

### 出处

- `课件_05_强化学习.pdf` 第 39 页（RL 算法谱系）、第 40 页（model-based vs model-free）、第 41 页（value-based vs policy-based 的优缺点）、第 42 页（on-policy / off-policy 定义）、第 43 页（Q 函数与函数逼近 $Q(s,a\mid\omega)$、Q 表）、第 44 页（奶酪例子：$\alpha=0.1$、$\gamma=0.99$、$+1/+10/-10$）、第 45 页（Q学习更新式与 GLIE）、第 46–49 页（初始化、$\epsilon$-greedy 选动作、执行、更新；算例 $0+0.1\times[1+0.99\times0-0]=0.1$）、第 50–51 页（DQN 的动机与 Q-network）、第 53–56 页（Atari 网络结构：$84\times84\times4$、256 单元、4–18 个动作）、第 57 页（经验回放与目标值 $y$）、第 58 页（固定 Q 目标、$\omega^{-}$）、第 59–66 页（DQN 伪代码）、第 67–68 页（策略梯度、$J(\theta)$、梯度上升）、第 69–70 页（actor / critic 的功能与组合动机）、第 72–75 页（Atari、Cart-Pole、MuJoCo、围棋四要素）、第 76–79 页（自动驾驶、工业、金融、NLP、医疗、推荐、AlphaGo Zero、竞价、机器人抓取）。
- 真题信号：`往年题_2324期末试卷B.pdf` 第 6 页 Q2(a)(iii)（actor/critic 5 分，原题措辞见第八节）；`往年题_2324期末试卷B答案.pdf` 第 3–4 页（评分方案：actor 1 分、critic 1 分、"3 mark for any reasonable explanation"）。

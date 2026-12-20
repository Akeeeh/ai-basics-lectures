# 第23章 词嵌入与HMM词性标注

> 本章用途：期末 Q4(b) 的 7 分要你填一张 $4\times4$ 的标签共现表，Q4(c) 的 8 分要你按 $(i,W)$ 列出训练样本对。两问都不考理解，只考"按规则数数"。本章把规则拆成可照抄的四步模板，各配一道真题全演算；读完你应该能在 15 分钟内独立填完表、列全样本。

## 一、这两问在卷面上长什么样

| 小问 | 分值 | 你要交的东西 | 判分单位 |
|---|---|---|---|
| Q4(b) | 7 | $4\times4$ 共现表：行 = 前一个标签，列 = 当前标签，含 `<Start>`/`<End>` | 每格 0.5 分（表里已给 2 格，剩 14 格） |
| Q4(c) | 8 | 三组 $(i,W)$ 下的训练样本对，有序对（中心词, 上下文词） | i) 每对 1 分；ii) 每对 1 分；iii) 每对 0.5 分 |

Q4(b) 的上游是隐马尔可夫模型（Hidden Markov Model, HMM），Q4(c) 的上游是 Word2Vec。两条线各自独立，可以分开练。经典 NLP 流水线、歧义与通信模型见第 22 章；RNN、LSTM、Transformer 与 LLM 见第 24 章，本章不重复。

## 二、为什么需要词嵌入：one-hot 的两个硬伤

### one-hot 是什么

词袋模型（bag of words）把句子看成词的集合，每个词用独热编码（one-hot encoding）表示：

$$\mathbf x_{\text{apple}}=[0,0,\ldots,1,\ldots,0]^{\top}\in\{0,1\}^{|V|}$$

$|V|$ 是词表大小，向量里只有代表 apple 的那一维是 1，其余全 0。

**硬伤一：维度爆炸。** 词表有多少词，向量就有多少维。词表 5 万，每个词就是 5 万维；存储和计算都随 $|V|$ 线性增长。若接到全连接层，第一层权重就是 $|V|\times d$，参数量跟着爆炸；而向量 99.99% 是 0，算了一大半等于没算。

**硬伤二：没有相似性。** 任意两个不同词的 one-hot 向量点积为 0：

$$\mathbf x_a\cdot\mathbf x_b=0\quad(a\neq b)$$

余弦相似度自然也是 0。于是 apple 与 orange、eat 与 eating，在模型眼里和 apple 与 algebra 一样"毫无关系"。课件原话是：词袋模型维度高、稀疏，**无法刻画语义（semantics）与形态（morphology）**。模型对每个词都从零学起，用不上"相似词共享规律"这层泛化。

### 分布假设与稠密向量

出路是换表示：不再用 $|V|$ 维的 0/1 向量，而用几十到几百维的稠密实数向量，例如

$$\mathbf v_{\text{apple}}=[0.315,\ 0.136,\ 0.831]$$

这就是词嵌入（word embedding）：把词映射成一组连续数字，供机器学习算法使用。它背后是**分布假设（distributional hypothesis）**——一个词的意思由它常出现的上下文决定；上下文分布相似的词，意思也相近。课件把这层对应写成 "similar distributions → similar meanings"。

于是"语义相似"变成了"几何接近"：相似的词在向量空间里距离近、方向接近。学习信号也随之而来：不需要人工标注，只要一个语料库，看每个词周围常出现哪些词。课件给的经典做法是"共现矩阵 + 奇异值分解（SVD）"，直接但慢；Word2Vec 是更快的神经网络做法。

## 三、词向量与向量空间：余弦、欧氏、类比

### 向量空间模型

每个词是 $d$ 维实数空间 $\mathbb R^d$ 中的一个点，$d$ 远小于 $|V|$。单个维度通常没有可命名的含义，有意义的是**相对位置**：距离、夹角、方向差。词向量落在同一个空间后，词与词、句与句、文档与文档就可以比较了。

### 余弦相似度

余弦相似度（cosine similarity）只看夹角，不看长度：

$$\cos(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\,\|\mathbf b\|}=\frac{\sum_{k=1}^{d}a_kb_k}{\sqrt{\sum_{k=1}^{d}a_k^2}\sqrt{\sum_{k=1}^{d}b_k^2}}$$

取值 $[-1,1]$：1 表示同向（语义几乎一致），0 表示正交（无关），$-1$ 表示反向。分母做了归一化，长短向量也能公平比较。

课件算例：king 的向量 $\mathbf K=[0.8,0.6]$，queen 的向量 $\mathbf Q=[0.7,0.9]$。

Step 1 点积：
$$\mathbf K\cdot\mathbf Q=0.8\times0.7+0.6\times0.9=0.56+0.54=1.1$$

Step 2 模长：
$$\|\mathbf K\|=\sqrt{0.8^2+0.6^2}=\sqrt{0.64+0.36}=1.0$$
$$\|\mathbf Q\|=\sqrt{0.7^2+0.9^2}=\sqrt{0.49+0.81}=\sqrt{1.3}\approx1.14$$

Step 3 代入：
$$\cos\theta=\frac{1.1}{1.0\times1.14}=\frac{1.1}{1.14}\approx0.9649$$

结论：0.9649 非常接近 1，说明两个向量方向几乎一致，语义高度相似。考场写法就是"公式 → 点积 → 模长 → 相除 → 一句结论"，五步各占一行，步骤分全拿到。

### 欧氏距离

欧氏距离（Euclidean distance）量两点之间的直线距离：

$$d(\mathbf a,\mathbf b)=\|\mathbf a-\mathbf b\|_2=\sqrt{\sum_{k=1}^{d}(a_k-b_k)^2}$$

仍用上面两个向量：
$$d(\mathbf K,\mathbf Q)=\sqrt{(0.8-0.7)^2+(0.6-0.9)^2}=\sqrt{0.01+0.09}=\sqrt{0.10}\approx0.316$$

分工：余弦看"方向像不像"，对长度不敏感，适合比较词义；欧氏距离看"位置近不近"，受长度影响。若所有向量都归一化到单位长度，两者给出的排序一致（【课件未覆盖，补充说明】这条等价性课件没写，考试只问定义时答各自公式即可）。

### king − man + woman ≈ queen 的三步

课件 p018 的类比题是"man 之于 woman，相当于 king 之于 ?"。课件给的三步推理：

1. **看懂关系**：man 与 woman 是同一概念的阳性/阴性版本，差一个"性别"。
2. **迁移关系**：king 是阳性，套同一个性别关系，应找它的阴性版本。
3. **得出答案**：queen。

向量空间里，这三步可以写成一次向量加减：

$$\mathbf v_{\text{target}}=\mathbf v_{\text{king}}-\mathbf v_{\text{man}}+\mathbf v_{\text{woman}}$$

再在词表里找与 $\mathbf v_{\text{target}}$ 余弦相似度最大的词，结果就是 queen。等价写法：先算"性别方向" $\mathbf v_{\text{woman}}-\mathbf v_{\text{man}}$，再加到 $\mathbf v_{\text{king}}$ 上。

为什么是"≈"不是"="：词向量是训练出来的近似，语料有噪声、词有多义、低频词估不准，代数关系不会严丝合缝。答题时补一句"取余弦最大的词作为答案"，比只写等式完整。

【课件未覆盖，补充说明】"对全词表逐个算余弦、取最大"这一步课件没展开，课件只给了等式 king − man + woman = queen；若考试问"如何用向量运算得到 queen"，补上检索这一步才是完整答案。

## 四、Word2Vec：CBOW、skip-gram 与训练样本

### 两种架构，只差预测方向

Word2Vec 用一个小神经网络从上下文里学词向量，两种架构：

| | CBOW（Continuous Bag of Words） | skip-gram |
|---|---|---|
| 输入 | 窗口内 $2W$ 个上下文词 | 1 个中心词 |
| 输出/预测 | 中心词 | 窗口内每个上下文词 |
| 一句话 | 完形填空：I love to ___ deep learning | 由一个词猜它会和谁搭配 |
| 特点 | 训练快，适合大数据、高频词 | 慢一些，语义关系更好，适合小数据 |

CBOW 是连续词袋模型（Continuous Bag of Words），skip-gram 常译"跳字模型"。两者训练完得到的是同一张嵌入矩阵（embedding matrix），区别只在"谁当输入、谁当标签"：同一批样本对，CBOW 把上下文当输入、中心词当输出；skip-gram 反过来。Q4(c) 的样本对按（中心词, 上下文词）给分，照这个顺序写即可。

### 滑窗怎么产生样本

设句子为 $W_1W_2\ldots W_n$，上下文窗口（context window）大小为 $W$，中心词下标为 $i$。规则三条：

1. 取中心词左右**各 $W$ 个**词：$W_{i-W},\ldots,W_{i-1}$ 与 $W_{i+1},\ldots,W_{i+W}$；
2. 下标越界就截断（句首左边没有词，句尾右边没有词），不跨句；
3. 不取中心词自己，每个上下文词与中心词组成一个有序对 $(W_i,W_{i+k})$。

对数可以直接验算：
$$N_{\text{pairs}}=\min(W,i)+\min(W,n-1-i)$$

课件 p026 的原话：$W_i$ 是输入（中心词），若窗口大小为 2，则 $W_{i-2},W_{i-1},W_{i+1},W_{i+2}$ 是上下文，样本为 $[(W_i,W_{i-2}),(W_i,W_{i-1}),(W_i,W_{i+1}),(W_i,W_{i+2})]$。另有步长 $S$（step size），窗口每次平移 $S$ 个词；$S$ 只影响"取哪些中心词"，Q4(c) 直接把 $i$ 给你，不涉及 $S$。

### 四步模板（考场照抄）

① **标下标**：从 0 开始，把句子写成"下标—词"两行；大小写不同的词按不同词处理（The = 0，the = 4）。

② **定窗口**：写下 $i-W$ 到 $i-1$、$i+1$ 到 $i+W$ 两段下标。

③ **截断**：小于 0 的丢掉，大于 $n-1$ 的丢掉；用 $N=\min(W,i)+\min(W,n-1-i)$ 核对对数。

④ **成对**：按"先左后右、从左到右"的顺序，写成（中心词, 上下文词），一个上下文词一行。

### 嵌入矩阵：one-hot 查表就是矩阵乘法

所有词向量摞在一起，就是嵌入矩阵：

$$\mathbf E\in\mathbb R^{|V|\times d}$$

行数 = 词表大小 $|V|$，列数 = 向量维度 $d$。一个词的 one-hot 行向量 $\mathbf x$（$1\times|V|$）右乘 $\mathbf E$，得到它的词向量（$1\times d$）：$\mathbf x\mathbf E=\mathbf v_w$。因为 $\mathbf x$ 只有一个 1，乘积就是把 $\mathbf E$ 的那一行原样取出来——所谓"查表"，本质是矩阵乘法。课件算例：

$$[0\ 0\ 0\ 1\ 0]_{1\times5}\times
\begin{bmatrix}
17&24&1\\
23&5&7\\
4&6&13\\
10&12&19\\
11&18&25
\end{bmatrix}_{5\times3}
=[10\ 12\ 19]_{1\times3}$$

矩阵是 $5\times3$：5 个词、3 维；one-hot 的 1 在第 4 位，取出的就是第 4 行。考试若问形状，答"词表大小 × 维度"；若问参数量，答 $|V|\times d$。

### 真题 Q4(c)：三组 $(i,W)$ 全演算

句子与下标：

| 下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 词 | The | burglar | jumps | off | the | compound | wall |

$n=7$。

| 小问 | $i$ | $W$ | 左邻下标 | 右邻下标 | 样本对（每行一对） | 对数 | 分值 |
|---|---|---|---|---|---|---|---|
| i | 2 | 1 | 1（burglar） | 3（off） | (jumps, burglar)<br>(jumps, off) | $\min(1,2)+\min(1,4)=2$ | 2 |
| ii | 1 | 2 | 0（The）；$-1$ 截断 | 2（jumps）、3（off） | (burglar, The)<br>(burglar, jumps)<br>(burglar, off) | $\min(2,1)+\min(2,5)=3$ | 3 |
| iii | 0 | 6 | 无（$-6$ 到 $-1$ 全截断） | 1–6（burglar, jumps, off, the, compound, wall） | (The, burglar)<br>(The, jumps)<br>(The, off)<br>(The, the)<br>(The, compound)<br>(The, wall) | $\min(6,0)+\min(6,6)=6$ | 3 |

三个小问放在一起看，规律很清楚：**窗口只认下标距离，不认词形**；距离超过 $W$ 一律不取，越界就截断。ii) 里下标 4 的 the 距离为 3，超出 $W=2$，不能写；iii) 里 The 与 the 是两个不同下标，都要写。

### 五个高频丢分点

1. **多取一个**：ii) 里把 the（下标 4）写进去，最常见。
2. **取了自己**：把 $(W_i,W_i)$ 写进样本。
3. **写反方向**：写成（上下文, 中心词）。官方答案统一是（中心词, 上下文词）。
4. **合并大小写**：把 The 与 the 当同一个词，导致 iii) 少一对。
5. **用 $S$ 平移**：Q4(c) 固定 $i$，只列这一个中心词的样本，不要滑遍全句。

## 五、HMM 词性标注：状态、观测与两张概率表

### 任务：给每个词贴标签

词性标注（part-of-speech tagging, POS tagging）就是给句中每个词标上名词、动词、情态动词等类别。HMM 把它看成一个生成过程：**状态（state）**是词性标签 $t_i$，**观测（observation）**是词 $w_i$。标签序列 $t_1\ldots t_n$ 隐藏，词序列 $w_1\ldots w_n$ 可见；模型要反推最可能的标签序列。

### 两个假设与序列概率

- **一阶马尔可夫假设**：当前标签只依赖前一个标签，
$$P(t_i\mid t_1,\ldots,t_{i-1})=P(t_i\mid t_{i-1})$$
- **输出独立假设**：当前词只依赖当前标签，
$$P(w_i\mid t_1,\ldots,t_i,w_1,\ldots,w_{i-1})=P(w_i\mid t_i)$$

于是整条"标签 + 词"序列的概率，是转移概率与发射概率的连乘：

$$P(t,w)=P(t_1\mid\langle Start\rangle)\left[\prod_{i=2}^{n}P(t_i\mid t_{i-1})\right]P(\langle End\rangle\mid t_n)\prod_{i=1}^{n}P(w_i\mid t_i)$$

课件 p032 把它压缩成一行：$P(\text{sequence})=P(\text{transitions})\times P(\text{emissions})$。记不住长公式，就记这行。

### 起始与结束标记

`<Start>` 和 `<End>` 是两个虚拟标签：`<Start>` 放在每句第一个标签之前，`<End>` 放在最后一个标签之后，不对应任何词。作用有二：给"句首第一个标签"和"句尾最后一个标签"建模（否则句首名词与句中名词无法区分）；让每句概率以 $P(t_1\mid\langle Start\rangle)$ 开头、以 $P(\langle End\rangle\mid t_n)$ 收尾，概率链完整。

### 发射概率：按标签分行数词

发射概率（emission probability）回答"标签 $t$ 生成词 $w$ 的概率"：

$$P(w\mid t)=\frac{\text{count}(w,t)}{\text{count}(t)}$$

分母是**该标签出现的总次数**，不是词表大小。课件 p034–p035 的计数表（词 × 标签）：

| 词 | Noun | Model | Verb |
|---|---|---|---|
| Mary | 4 | 0 | 0 |
| Jane | 2 | 0 | 0 |
| Will | 1 | 3 | 0 |
| Spot | 2 | 0 | 1 |
| Can | 0 | 1 | 0 |
| See | 0 | 0 | 2 |
| pat | 0 | 0 | 1 |
| **列和** | **9** | **4** | **4** |

归一化后列和为 1：$P(\text{Mary}\mid N)=4/9$，$P(\text{Will}\mid M)=3/4$，$P(\text{See}\mid V)=2/4$。同一个 Will 在 N 列和 M 列都有计数——同一个词在不同词性下出现，这正是发射概率必须"按标签分行"统计的原因，也是 HMM 能处理 Will 这类歧义词的关键。

### 转移概率：共现表按行归一

转移概率（transition probability）回答"前一个标签是 $t'$ 时，下一个标签是 $t$ 的概率"：

$$P(t\mid t')=\frac{\text{count}(t',t)}{\text{count}(t')}$$

计数表就是 Q4(b) 要填的共现（co-occurrence）表：**行 = 前一个标签，列 = 当前标签**，格子填"这样的相邻对出现了几次"。归一化时**每一行除以该行的和**（行和 = 该标签出现的次数）。课件 p036–p037 的例子：

| 前\后 | N | M | V | \<End\> |
|---|---|---|---|---|
| \<Start\> | 3 | 1 | 0 | 0 |
| N | 1 | 3 | 1 | 4 |
| M | 1 | 0 | 3 | 0 |
| V | 4 | 0 | 0 | 0 |

M 行合计 4，整行除以 4，得 $P(N\mid M)=1/4$、$P(V\mid M)=3/4$；N 行合计 9，整行除以 9。这张表来自 4 句语料，所以 `<Start>` 行和为 4。

### HMM 如何选标签序列

给定词序列，HMM 枚举所有候选标签序列，逐个算 $P(t,w)$，取概率最大的那条：

$$\hat t=\arg\max_t P(t,w)$$

三个标签、$n$ 个词就有 $3^n$ 条候选，直接枚举很快爆炸。实际用维特比算法（Viterbi algorithm）：从左到右扫描，每个位置、每个标签只保留"到达这里且以该标签结尾"的最高分路径，记下分数和回退指针，走到 `<End>` 后回溯出整条路径。

【课件未覆盖，补充说明】课件只写到"需要转移概率与发射概率"（p033），没有展开 Viterbi 的递推式。若考试问"HMM 怎样选标签序列"，答"算所有候选序列的转移×发射概率，取最大；实际用 Viterbi 动态规划避免枚举"即可，不要求写递推。递推式供参考：
$$\delta_i(t)=\max_{t'}\left[\delta_{i-1}(t')\,P(t\mid t')\right]P(w_i\mid t)$$

### 把公式代一次

用课件 p034–p037 的两张表，算 "Mary can see Spot" 标成 N M V N 的概率：

$$P=P(N\mid S)P(\text{Mary}\mid N)P(M\mid N)P(\text{Can}\mid M)P(V\mid M)P(\text{See}\mid V)P(N\mid V)P(\text{Spot}\mid N)P(E\mid N)$$

$$=\frac34\cdot\frac49\cdot\frac39\cdot\frac14\cdot\frac34\cdot\frac24\cdot\frac44\cdot\frac29\cdot\frac49\approx1.03\times10^{-3}$$

注意这张表来自课件语料（4 句），不是 Q4(b) 的三句语料。算概率时逐项写出来，比直接报一个数更能拿步骤分。

## 六、真题 Q4(b)：三句话数出 4×4 共现表

### 第一步：逐句标标签

难点是 Will：它既能作人名（Noun），又能作情态动词（Model，即 modal）。

| 句 | 词序列 | 标签序列 |
|---|---|---|
| 1 | Jane will eat apple | N M V N |
| 2 | Will can meet Jane | N M V N |
| 3 | Will Jane meet Will? | M N V N |

判断依据是句法位置，不是大小写：

- 句 2 的 Will 后接 can。若 Will 也当情态动词，两个情态动词连用不合法；当人名（"威尔能见简"）才通，所以是 N。
- 句 3 句首的 Will 后接 Jane（主语），只能是情态动词（"简会见到威尔吗"），记 M；句末的 Will 是 meet 的宾语，只能是人名，记 N。

这一步写出来本身就有过程分；标签错了，后面 14 格会连锁错，宁可多花一分钟。

### 第二步：加边界

每句前面加 `<Start>`、后面加 `<End>`：

1. `<Start>` N M V N `<End>`
2. `<Start>` N M V N `<End>`
3. `<Start>` M N V N `<End>`

### 第三步：列相邻对

按"前一个标签 → 当前标签"逐句写出全部相邻对（4 个词 → 5 个对）：

| 句 | 相邻对 |
|---|---|
| 1 | S→N，N→M，M→V，V→N，N→E |
| 2 | S→N，N→M，M→V，V→N，N→E |
| 3 | S→M，M→N，N→V，V→N，N→E |

（S = `<Start>`，E = `<End>`。）

### 第四步：累加填表

把三句的对子按"前一个标签（行）→ 当前标签（列）"累加：

| 行\列 | Noun | Model | Verb | \<End\> |
|---|---|---|---|---|
| \<Start\> | 2 | 1 | 0 | 0 |
| Noun | 0 | 2 | 1 | 3 |
| Model | 1 | 0 | 2 | 0 |
| Verb | 3 | 0 | 0 | 0 |

逐格来源，抄下来备查：

- `<Start>` 行：句 1、2 句首是 N，记 2；句 3 句首是 M，记 1；没有句子以 V 开头，也没有空句，V 与 `<End>` 记 0。
- Noun 行：N→M 在句 1、2 各一次，记 2；N→V 只在句 3 出现（Jane→meet），记 1；N→`<End>` 三句结尾都是 N，记 3；N→N 没有，记 0。
- Model 行：M→V 在句 1、2 各一次，记 2；M→N 只在句 3（Will→Jane），记 1；M→`<End>` 没有（句 3 以 N 收尾），记 0；M→M 没有，记 0。
- Verb 行：三句的 V 后面都接 N（eat→apple、meet→Jane、meet→Will），记 3；其余全 0。

### 第五步：验算（30 秒，能救回 1–2 分）

三个等式，全对才交卷：

1. **行和 = 该标签出现次数**：`<Start>` 行和 3 = 句子数；Noun 行和 $0+2+1+3=6$ = N 出现次数（句 1 的 Jane、apple，句 2 的 Will、Jane，句 3 的 Jane、Will）；Model 行和 3；Verb 行和 3。
2. **列和 = 各标签出现次数**：Noun 列 $2+0+1+3=6$；Model 列 $1+2+0+0=3$；Verb 列 $0+1+2+0=3$；`<End>` 列 3 = 每句一个句尾。
3. **全表总和 = 15**：每句 4 个词有 5 个转移（1 个 `<Start>` + 3 个词间 + 1 个 `<End>`），三句共 15。

行和与列和两边对得上，说明没有漏对、也没有重复计数。7 分 = 14 个待填格 × 0.5 分，错一格只丢 0.5；但如果标签定错，整行整列会连锁错——验算就是查这个。

### 顺手归一化成转移概率

题目只要计数，不要求概率；但下一问若让算序列概率，就要用归一化后的表（每行除以行和）：

| 前\后 | Noun | Model | Verb | \<End\> |
|---|---|---|---|---|
| \<Start\> | 2/3 | 1/3 | 0 | 0 |
| Noun | 0 | 2/6 | 1/6 | 3/6 |
| Model | 1/3 | 0 | 2/3 | 0 |
| Verb | 1 | 0 | 0 | 0 |

### 一个题干细节

题干把标签写成 "Model"，指的是情态动词（modal），即 will/can 这一类，不是"模型"。读题时不要被这个词带偏；表头照抄 Model 即可。

## 七、两问共用的检查动作

| 检查项 | Q4(b) 共现表 | Q4(c) 样本对 |
|---|---|---|
| 单位 | 相邻标签对（含边界） | 中心词与窗口内词 |
| 方向 | 行 = 前，列 = 后 | （中心词, 上下文词） |
| 数量守恒 | 行和 = 标签次数；总和 = 5 × 句数 | $\min(W,i)+\min(W,n-1-i)$ |
| 边界 | `<Start>`/`<End>` 每句各一次 | 越界截断，不跨句 |
| 时间 | 8–10 分钟 | 6–8 分钟 |

两问都不需要推导，只需"先把单位定对，再机械枚举，最后用守恒量验算"。练到能不看讲义默写出第四步的表和 Q4(c) 的三组答案，这 15 分就稳了。

## 查阅

### 关键术语

| 术语 | 中文 | 一句话解释 |
|---|---|---|
| Word embedding | 词嵌入 | 把词映射成稠密实数向量的技术 |
| One-hot encoding | 独热编码 | 只有一维为 1、其余为 0 的稀疏向量，维度等于词表大小 |
| Distributional hypothesis | 分布假设 | 上下文分布相似的词，意思相近 |
| Cosine similarity | 余弦相似度 | 两向量点积除以模长乘积，衡量方向相似性 |
| Euclidean distance | 欧氏距离 | 两向量差的 $L_2$ 范数，衡量绝对位置接近程度 |
| CBOW | 连续词袋模型 | 用上下文预测中心词的 Word2Vec 架构 |
| Skip-gram | 跳字模型 | 用中心词预测上下文的 Word2Vec 架构 |
| Context window | 上下文窗口 | 中心词左右各取 $W$ 个词的取词范围 |
| Embedding matrix | 嵌入矩阵 | $\vert V\vert\times d$ 的矩阵，每行是一个词的向量 |
| HMM | 隐马尔可夫模型 | 用隐藏状态序列生成观测序列的概率模型 |
| POS tagging | 词性标注 | 给每个词标上名词、动词等词性标签 |
| Transition probability | 转移概率 | $P(t_i\mid t_{i-1})$，前一个标签到当前标签的概率 |
| Emission probability | 发射概率 | $P(w_i\mid t_i)$，标签生成某个词的概率 |
| Co-occurrence | 共现 | 两个标签（或词）相邻出现的计数 |
| Viterbi algorithm | 维特比算法 | 用动态规划求最可能标签序列的算法 |

### 考点

- 高：Q4(b) 共现表 14 格，每格 0.5 分；Will 的词性判断与行和验算。
- 高：Q4(c) 三组 $(i,W)$ 的样本对；边界截断、对数公式、The/the 区分。
- 中：余弦相似度手算（公式、点积、模长、0.9649）；余弦与欧氏距离的分工。
- 中：CBOW 与 skip-gram 的预测方向、适用场景；嵌入矩阵形状与 one-hot 查表。
- 中：$P(\text{sequence})=P(\text{transitions})\times P(\text{emissions})$；发射/转移概率的分母。
- 低：Viterbi 的直觉（课件未展开，答"动态规划避免枚举"即可）。

### 小测

**1.** 仍用 "The burglar jumps off the compound wall"，求 $i=6,\ W=2$ 的样本对。

<details><summary>答案</summary>
中心词 wall（下标 6），左边取 4（the）、5（compound），右边越界截断。样本对：(wall, the)、(wall, compound)。对数 $\min(2,6)+\min(2,0)=2$。注意按"从左到右"应写 (wall, the) 在前、(wall, compound) 在后。
</details>

**2.** 在 Q4(b) 的三句语料后追加 "Jane can eat apple"，共现表哪几格各加 1？

<details><summary>答案</summary>
标签序列 N M V N，相邻对为 S→N、N→M、M→V、V→N、N→E，所以 `<Start>`→Noun、Noun→Model、Model→Verb、Verb→Noun、Noun→`<End>` 五格各加 1。
</details>

**3.** 设 $\mathbf a=[1,0]$，$\mathbf b=[1,1]$，求余弦相似度与欧氏距离。

<details><summary>答案</summary>
点积 $=1\times1+0\times1=1$；$\|\mathbf a\|=1$，$\|\mathbf b\|=\sqrt2\approx1.414$；$\cos=1/1.414\approx0.707$。欧氏距离 $=\sqrt{(1-1)^2+(0-1)^2}=1$。
</details>

**4.** 一句话说出 CBOW 与 skip-gram 的区别，并写出嵌入矩阵的形状。

<details><summary>答案</summary>
CBOW 用上下文预测中心词，skip-gram 用中心词预测上下文；嵌入矩阵形状为词表大小 × 向量维度（$|V|\times d$），one-hot 行向量右乘它即取出对应词向量。
</details>

### 出处

- `草稿/010_课件_09_自然语言处理导论.md` p031–p038：HMM 总览、$P(\text{sequence})$、POS 标注、发射计数/概率、转移共现/概率。
- `草稿/011_课件_10_深度学习与NLP.md` p011–p031：词袋与 one-hot、稠密向量与向量空间、词嵌入定义、king/queen 类比、余弦公式与算例、CBOW/skip-gram、嵌入矩阵、滑窗样本、优势与 GloVe。
- `草稿/021_往年题_2324期末试卷B.md` p013–p014：Q4(b)、Q4(c) 题干。
- `草稿/022_往年题_2324期末试卷B答案.md` p008–p010：Q4(b) 官方表与每格 0.5 分、Q4(c) 三组答案与分值。

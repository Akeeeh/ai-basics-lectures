# 第25章 生成式AI与AI的未来

> 本章用途：把最后两个课件收成一条线——生成式 AI 是怎么造出来的、能干什么、代价是什么、会在哪里出错、接下来往哪走。
> 期末直接考的不是计算，而是 4–6 分简答：给你一个「生成式 AI 的伦理问题」或「AI 的局限」，你能不能在 3 分钟内写出「名称 + 机制 + 例子 + 应对」。
> 用法不是通读，而是背三张答题卡（第五节）、六条局限（第六节）和一张总览表（第八节）。凡标【课件未覆盖，补充说明】处，都是课件没写、为把答案补完整加的一句，考场上不写也不扣分。

## 一、生成式 AI 的版图：任务、模型、输入输出

生成式 AI（Generative AI）指能产出**新内容**的模型。课件第 30 页把产出分四栏：文本、代码、图像、视频/3D/游戏，并给了一条 2020 到 2030 的能力爬坡线。**它不是某一个产品，而是一组「从初稿到终稿」的能力。**

| 任务 | 代表模型/产品 | 输入 → 输出 | 课件依据 |
|---|---|---|---|
| 文本与对话 | GPT 系列、ChatGPT | 提示词 → 续写、回答、改写 | 012 第 3–19 页；013 第 16 页 |
| 图像 | DALL·E、Midjourney、Stable Diffusion【课件未覆盖，补充说明】 | 文字描述 → 图像 | 012 第 30 页 IMAGES 栏（只写 Art / Logos / Photography，未点名产品） |
| 代码 | GitHub Copilot【课件未覆盖，补充说明】 | 注释或半行代码 → 补全、多行函数 | 012 第 30 页 CODE 栏 |
| 音频 | 课件未点名产品【课件未覆盖，补充说明】 | 文本 → 语音、音乐 | 012 第 36 页假内容（deepfake）风险 |
| 视频/3D/游戏 | Sora、Runway 等【课件未覆盖，补充说明】 | 文本或图像 → 短视频、3D 资产 | 012 第 30 页 VIDEO / 3D / GAMING 栏 |

第 30 页读成三句：**文本**从基础文案到长文/二稿，再到「终稿好于人类平均」；**代码**从一行补全到多行生成，再到「文本生成产品」；**图像/视频**从艺术、Logo，到 mock-up，再到终稿。课件用「?」标的是**预期**，答题写 "the courseware projects that..." 比写 "AI can already..." 稳。

产业侧：技术采用走 S 曲线（S-curve），先发者有品牌与切换成本优势，但要承担研发、供应链与需求不确定的代价——**"There is no free lunch. Just strategic tradeoffs."**（第 27 页）

## 二、ChatGPT 是怎么做出来的：四步流水线

课件第 4 页把训练压成两阶段：**预训练**与**微调**；加上产品化就是四步。

### 1. Transformer：2017 年那句 "Attention is all you need"

2017 年的论文提出 Transformer（变换器）架构（第 8 页）。三个关键词：**位置编码（positional encoding）**、**注意力（attention）**、**自注意力（self-attention）**。大白话（第 9 页）：用「用法的相似性、数值距离」判断词与词有多近，再据此算下一个 token 的概率——**"It's just Math"**。

它带来的不是结构细节（归第 24 章），而是四件事（第 20–22 页）：**可并行**（整句同时算，训练快）、**能处理长距离依赖**（注意力直连远处的词，不受梯度消失拖累）、**上下文理解更好**（每个词与全句所有词发生关系）、**对变长序列更灵活**。这四条就是「Transformer 带来了什么」的标准答案。

### 2. 自监督预训练：文本自己给答案

数据是**数万亿词的无标注文本**（网页、书、代码），任务是**预测下一个词**（第 5 页）。为什么不用人工标注？因为**文本自己就是答案**：给 "The cat sat on the ..."，目标就是 "mat"。课件把它类比成 Word2Vec 的滑窗，叫**自监督（self-supervised）**。这一步学到语法、一般事实与语言模式，产出**基座模型（base model）**，训练要数月、上千块 GPU。

基座只会续写，第 5 页有一个经典演示：让它 "Explain the moon landing to a 6 year old"，GPT-3 不回答，而是接着列 "Explain the theory of gravity... Explain the theory of relativity..."。**它不是回答，是续写。**

### 3. 指令微调与对齐：从「续写器」到「助手」

**SFT（Supervised Fine-Tuning，监督微调）**：人类写几千条「提示词 + 理想答案」，模型照着模仿（第 6 页）。学的不是新知识，而是**指令格式、语气与回答风格**。

**RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）**：同一问题生成多个答案，由人类**排序**，模型从偏好里学（第 7 页）。为什么排序？**比较两个答案比写出完美答案容易**。它学的是 helpful、honest、safe 三种偏好，也就是**对齐（alignment）**：*making AI systems do what humans intend and stay helpful, honest and safe.*

【课件未覆盖，补充说明】工程上先用奖励模型（reward model）学偏好，再做强化学习；课件只到「人类排序」，答题写课件那层即可。

### 4. 对话产品化：模型之外还有一层

ChatGPT 是「对齐后的模型 + 对话界面 + 系统提示 + 安全策略」的乘积。第 3 页两句值得背：它 **"trained to decline inappropriate requests"**，但 **"may occasionally produce harmful instructions or biased content"**。前者是护栏，后者是承认护栏不完美。第 19 页定位：大语言模型（LLM）是 **"jack of all trades"**，用法是 **"collaborate"**——copilot、assistant、agent，而不是 oracle（神谕）。

## 三、能力与代价：参数、数据、上下文、算力

### 1. 参数量：课件只说「越来越大」

第 24 页：模型 progressively larger 后开始超过人类基准，但同页提醒 **"they often fall short in the real world"**——**基准高分 ≠ 真实世界可靠**。

【课件未覆盖，补充说明】GPT-1 约 1.17 亿参数，GPT-2 约 15 亿，GPT-3 约 1750 亿，GPT-4 未公开。参数不是能力的唯一变量，数据质量与后训练同样关键，否则会写成「参数越大越聪明」的片面答案。

### 2. 训练数据：一张能直接引用的 GB 表

第 3 页（013）的数据来源统计，单位 GB：

| 模型 | Wikipedia | Books | Journals | Reddit links | CC | Other | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-1 | — | 4.6 | — | — | — | — | 4.6 |
| GPT-2 | — | — | — | 40 | — | — | 40 |
| GPT-3 | 11.4 | 21 | 101 | 50 | 570 | — | 753 |
| The Pile v1 | 6 | 118 | 244 | 63 | 227 | 167 | 825 |
| Megatron-11B | 11.4 | 4.6 | — | 38 | 107 | — | 161 |
| MT-NLG | 6.4 | 118 | 77 | 63 | 983 | 127 | 1374 |
| Gopher | 12.5 | 2100 | 164.4 | — | 3450 | 4823 | 10550 |

三个读法：**总量差三个数量级**（4.6 → 10,550 GB）；**来源结构不同**（GPT-3 有 570 GB 来自 CC，Gopher 光 Books 就 2100 GB）；**关键领域反而缺数据**——医疗诊断、灾害预测因隐私限制或获取成本拿不到（第 3 页）。所以「数据依赖」不是「数据不够多」，而是「关键数据拿不到」。

### 3. 涌现能力：规模跨过阈值后「突然会了」

【课件未覆盖，补充说明】涌现能力（emergent abilities）指规模跨过阈值后，突然出现小模型没有的能力：上下文学习、多步推理、指令泛化。课件用 "quick learners" 与 "jack of all trades" 说同一件事。答题带一句批判：**这是基准上的涌现，不等于理解**；第 24 页自己就写 "often fall short in the real world"。

### 4. 上下文长度：一次能读多少材料

【课件未覆盖，补充说明】上下文长度（context length）是模型一次能处理的 token 数：GPT-3 为 2048，GPT-4 常见版本 8K–32K，后续模型到 128K 甚至更长。意义是**把「检索」变成「放进上下文」**；限制是长上下文中间的信息容易被忽略（"lost in the middle"），而且越长越贵。

### 5. 推理成本：训练是一次性，推理是每次都付

【课件未覆盖，补充说明】训练是一次性大钱，推理（inference）每次调用都付，按 token 计费，输出常比输入贵。参数越大、上下文越长、生成越长越贵，所以产品上常「大模型做难题、小模型做高频简单题」，蒸馏、量化、路由都为这个三角服务。

### 6. 算力与能耗

第 6 页把成本拆成 computation（模型复杂度、训练时间、分布式计算）与 resource（存储、内存、带宽）两栏；第 7 页给了一次训练的环境账：**126 户丹麦家庭一年的用电、70 万升干净淡水、550 吨二氧化碳**。这三个数字是「算力与能耗」最硬的证据，第六节还会用到。

## 四、应用与客户：课件里的 Customers 页

第 28–35 页是客户与场景，收成一张表：

| 场景 | 课件的说法 | 客户价值 |
|---|---|---|
| 写作与摘要 | 基础文案/初稿 → 长文/二稿 → 终稿好于人类平均（第 30 页） | 把「从 0 到 1」的成本压到接近零 |
| 客服与体验 | Gartner：38% 的企业把客户体验与留存列为首要目的（第 32 页） | 更快响应、更稳话术、7×24 |
| 编程 | 一行补全 → 多行生成 → 文本生成产品草稿（第 30 页） | 减少样板代码，缩短交付 |
| 教育与办公 | 第 35 页 "levels the playing field between tech and non-tech"；第 19 页 copilot/assistant | 降低学习门槛，从下命令变一起改 |
| 图像与设计 | 艺术、Logo、摄影 → mock-up → 终稿；第 31 页 generative design | 快速出方案，人工筛选定稿 |
| 医药、材料、芯片 | 第 31 页：药物设计（制药）、材料科学、芯片设计、合成数据 | 把试错搬进模型，缩短研发 |

三个判断：

1. **38 / 26 / 17 / 7**（第 32 页）：客户体验与留存 38%、收入增长 26%、成本优化 17%、业务连续性 7%。**主战场是客户体验，不是单纯降本**。
2. **"Collaborative not command"**（第 33 页）：交互是人和模型来回改，不是下命令。
3. **怎么评估**（第 34 页）：语音用 WER（Word Error Rate），摘要/翻译用 ROUGE-L，事实性用 FactX，再加人类评估、精确率/召回率/F1 与基准真值（ground truth）。答「如何评估生成式应用」时把这串指标名写出来就是分。

## 五、Responsible AI：生成式 AI 特有的风险与三张答题卡

### 1. 先看「对齐」

第 7 页定义够用：让 AI **do what humans intend**，并保持 **helpful、honest、safe**。它不是技术模块，而是「SFT + RLHF + 产品护栏 + 上线后监控」的合称。第 36 页补了为什么现在必须谈：**AI 被数百万人使用，所以错误会被规模化（mistakes scale）**。

### 2. 五类风险与六（七）条原则

| 风险 | 表现 | 课件例子 | 应对 |
|---|---|---|---|
| 幻觉 | 编事实、编引用、编书名 | 哈利波特美国魔法学校（第 13–18 页） | 接地（grounding）+ 核验 |
| 偏见 | 从历史数据学来并放大 | Amazon 招聘工具 2018（第 38 页） | 补样、去代理变量、分群体评估、人工复核 |
| 隐私 | 用户粘贴敏感信息，数据被留存 | Samsung 工程师贴机密代码（第 41 页） | 最小收集、限权、留存期、加密 |
| 合成内容 | 假脸、假声、假视频，用于诈骗与误导 | 第 36 页 "fraud and misinformation" | 内容安全分级、检测、来源标识 |
| 版权与数据来源 | 训练语料授权不清、输出权属不清 | 第 04 章第 69 页 "who owns it" | 授权数据、记录来源、查重、合同约定 |

第 37 页有个小坑：**标题写 six，正文却列了七条**——公平包容、可靠安全、隐私安全、透明、可解释、人类监督、问责。问 six 写前六条、**问责**单列；问「原则有哪些」七条全写。课件也说明**没有唯一官方清单**。

### 3. 三张答题卡：只答「生成式」才有的问题

第 04 章已把通用 AI 的五个伦理挑战做成五张卡。本节只做**生成式特有**的三张。

**卡 A：幻觉与事实错误（Hallucination / Factual error）**

1. **名称**：Hallucination and factual errors。
2. **机制**：模型学的是「下一个词的概率」，不是事实真值表；它生成**看起来合理**的文本，没有内置现实校验，所以会**自信地错**，尤其在冷门事实上。
3. **例子**：第 13–18 页哈利波特演示——先说美国魔法学校是 Ilvermorny、在《火焰杯》，被纠正后改口《死亡圣器》，再改口 "The Salem Witches' Institute"；直到用户贴出原文才答对。第 19 页结论：**"agreement ≠ correctness"**。
4. **应对**：接地（文档、搜索、上下文）、要求引用、第二来源交叉核验、高风险事实人工复核。

> 英文句：LLMs generate plausible text rather than verified facts, so they can be confidently wrong, especially on niche details; grounding and independent verification reduce, but do not eliminate, this risk.

**卡 B：版权与训练数据来源（Copyright & data provenance）**

1. **名称**：Copyright and training-data provenance。
2. **机制**：预训练吃的是**数万亿词的无标注文本**（网页、书、代码，第 5 页），来源难逐条追溯、授权状态不清；生成结果又可能与训练样本相似，输出归谁所有没有统一答案。第 04 章第 69 页把这两问并列：**"who owns it"** 与 **"training data used appropriately"**。
3. **例子**：续写受版权保护的小说片段；生成与某插画师风格高度接近的图；企业把代码喂进模型后说不清产出能否商用。【课件未覆盖，补充说明】具体侵权判例各国仍在发展中，答题不要编案号。
4. **应对**：使用有许可/可商用的数据，记录数据来源（data provenance），输出做相似度查重，合同约定权属与责任，尊重权利人的 opt-out。

> 英文句：Generative models are trained on large corpora of web text, books and code whose provenance is hard to trace, so both the inputs (training data) and the outputs (ownership and similarity) raise copyright questions.

**卡 C：滥用与合成内容（Deepfake / Phishing）**

1. **名称**：Misuse and synthetic content。
2. **机制**：生成式 AI 把「伪造」的边际成本压到接近零，而且可以**批量、个性化**生产；假脸、假声、假视频和钓鱼邮件因此规模化、难辨别。
3. **例子**：deepfake 伪造名人或高管视频用于诈骗；AI 批量生成个性化钓鱼邮件；【课件未覆盖，补充说明】合成语音冒充亲友。
4. **应对**：内容来源标识（水印、元数据、内容凭证）、检测工具、身份验证、审慎监管（careful regulation）与安全措施（security measures）；企业侧还要有员工使用规范（Samsung 的教训）。

> 英文句：Because generative AI makes realistic synthetic media cheap and scalable, it lowers the cost of fraud and disinformation, so detection, provenance labelling and regulation are needed alongside model-level safeguards.

### 4. 和第 04 章怎么区分

| 题目问法 | 用哪套卡 | 理由 |
|---|---|---|
| "ethical challenges associated with AI"（2324 Q1b，6 分） | 第 04 章五卡：Privacy、Bias、Interpretability（或 Job displacement、Misuse） | 通用 AI 伦理，机制不依赖「生成」 |
| "ethical challenges specific to generative AI" | 本章三卡：幻觉、版权与数据来源、合成内容滥用 | 三个都因「会生成」而出现 |
| 问「偏见」 | 主答第 04 章 | 本章只把它当「继承风险」一句带过 |
| 问「滥用」 | 两章都可写，本章强调「成本与规模变了」 | 第 04 章讲「用于坏目的」，本章讲「为什么现在更容易」 |

一句话：**第 04 章答「AI 的伦理」，本章答「生成式 AI 的伦理」。**

## 六、AI 的局限（Part 4）：八条清单，六条必背

013 第 3–8 页是 Part 4。考试要「列 5 条并各举一例」，先给**六条必背**，再补两条加分项。

| # | 局限 | 一句话解释 | 一句话例子 |
|---|---|---|---|
| 1 | 逻辑与事实错误 | 多步推理会跳步、自相矛盾，事实会编 | 哈利波特细节反复改口（012 第 13–18 页）；013 第 15 页明说 "still many logic and factual mistakes" |
| 2 | 常识与因果弱 | 学到的是词共现，不是世界如何运转 | 能写出「把大象放进冰箱」的步骤，却判断不出大象塞不进家用冰箱【课件未覆盖，补充说明】 |
| 3 | 数据依赖 | 能力上限由数据决定，关键领域数据拿不到 | Gopher 用了 10,550 GB；医疗、灾害数据却因隐私与成本缺失（013 第 3 页） |
| 4 | 泛化不足 | 训练与测试分布一偏，性能就掉 | 白天晴天道路训练，遇夜间雨雪失效（013 第 5 页 domain shift） |
| 5 | 算力与能耗高 | 训练要上千 GPU、数月，电与水都是真成本 | 126 户丹麦家庭一年用电、70 万升淡水、550 吨 CO₂（013 第 7 页） |
| 6 | 可解释性差 | 黑箱给答案，说不清为什么 | AlphaGo 下出「不是人类的棋」，解说只能说 "I've never seen a human play this move"（013 第 4 页） |

三条展开（课件在这三处有细节，解释分在这里）：

- **数据依赖**：通用领域数据过剩，关键领域数据稀缺——医疗诊断、灾害预测因隐私与获取成本反而最难拿数据（第 3 页）。
- **泛化**：第 5 页叫 **domain shift（域偏移）**——视角、光照、分布变化都会让模型失准；训练集越窄，域偏移越致命。
- **算力与能耗**：第 6 页拆成 computation 与 resource 两栏；第 7 页的三个环境数字（126 户家庭、70 万升水、550 吨 CO₂）务必背。

两条加分项：

7. **鲁棒性与安全**：第 8 页列了对抗攻击（adversarial attack）、异常输入、数据质量与分布偏移；安全侧包括隐私、模型安全、基础设施与网络安全。课件判断：引入 AI 后网络安全发生**范式变化**。
8. **社会影响**：把 012 第 36 页「错误会被规模化」、第 38 页偏见、第 7 页能耗与第 04 章岗位替代**归纳**起来；答题点一句「规模让个别错误变成系统性问题」，细节回第 04 章。

## 七、AI 的未来方向（Part 5）：六条路线

013 第 10–20 页是 Part 5，主线是 **AGI（Artificial General Intelligence，通用人工智能）**，再用五条具体路线展开。

### 1. AGI：一个 agent 解决所有人类水平任务

2013 年 DeepMind 提出 AGI（第 10 页）：**"We seek a single agent which can solve any human-level task."** 课件公式是 $AI = RL + DL$——RL 定义目标，DL 提供机制。第 13 页再推进一格：$DL + IL + RL = AGI$，先模仿人类数据（imitation learning），再用 RL 探索未知环境。第 12 页判断模型从 CNN-based 走向 transformer-based；第 14 页：语言场景（摘要、写作、聊天）是**相连的任务分布（connected task distributions）**，比彼此独立的游戏场景更易迁移。

### 2. 多模态：GPT-4 用文本 + 图像训练

第 16 页：**GPT-4 uses texts and images to train the model**，标题写作 "Artificial Generative Intelligence"（课件原词）。意义不是「能看图」，而是**训练信号变宽**。

### 3. 工具调用与 agent：从「在脑子里想」到「动手做」

第 17 页：现在的 LLM **"just show their power in virtual or test world"**，像一个 **"person doing everything just in their head"**；下一步是**用工具影响真实世界**。第 18 页落到自动驾驶：基于大多模态模型做 foundation model，得到的不只是驾驶能力，而是一个**能和你对话的司机**。

### 4. 专用 vs 通用：从 common 到 professional

第 15 页：LLM 会 **"from common to professional"**，课件预期它能通过司法考试、超过人类程序员（这是**预测**，同页也承认它仍有大量逻辑与事实错误）。产品侧对应**垂直微调（vertical fine-tuning）**——012 第 30 页把「科学论文等垂直领域微调」放在 2023 年。**通用模型打底，专用模型赚钱**。

### 5. 监管与治理：风险越高，保障越强

012 第 36–45 页给了素材：四类风险、六（七）条原则、生命周期、内容安全分级。总原则一句：**higher-risk AI requires stronger safeguards**。三条路线：基于风险（欧盟 AI Act）、基于原则与行业主导（英国）、国际框架（UNESCO、NIST）。**没有唯一官方清单**，别把公司原则当法律。

### 6. 人机协作与自然语言编程

第 19 页的**提示公式（Prompt Formula）**：**1 Context → 2 Task → 3 Instruction → 4 Clarify → 5 Refine**。课件判断：**自然语言会成为新的编程语言**，"People can code with natural language that work as prompt." 配合 012 第 19 页的 copilot/assistant/agent 与第 33 页的 "collaborative not command"，就是「人机协作」的完整答案。第 20 页补一个方向：**AI for Science**——微软 ClimaX 用大模型做天气预报。

## 八、结课视角：七个板块怎么串成一条线

这门课回答四个递进的问题：**AI 是什么、该不该做**（导论 + 伦理，第 01–04 章）→ **世界不确定怎么表示**（概率、贝叶斯，第 05–07 章）→ **怎么从数据学**（ML → DL，第 08–15 章）→ **怎么决策、怎么看、怎么说**（RL → CV → NLP，第 16–24 章）→ **生成之后会怎样**（本章）。

一条线：**导论 → 不确定性 → ML → DL → RL → CV → NLP → 未来**；前七个是板块，最后一个是把前面所有板块的**代价与边界**摆上台面。

| 板块 | 核心问题 | 关键章 | 一句话 | 期末位置 |
|---|---|---|---|---|
| 导论与伦理 | AI 是什么、该不该做 | 01–04 | 定义、图灵测试、简史、五个伦理挑战 | Q1a、Q1b 简答 |
| 不确定性 | 不确定怎么算 | 05–07 | 条件概率、贝叶斯、贝叶斯网络 | Q1c 计算 16 分 |
| 机器学习基础 | 怎么从数据学 | 08–10 | 类型与流程、决策树、KNN、线性分类 | 概念 + 信息增益 |
| 深度学习 | 怎么学得更深 | 11–15 | 网络结构、损失、优化、CNN、RNN/LSTM | Q4d、Q3 前置 |
| 强化学习 | 怎么决策 | 16–18 | MDP、值迭代、Q learning、DQN | Q2 25 分 |
| 计算机视觉 | 怎么看见 | 19–21 | 成像、卷积、池化、应用 | Q3 25 分 |
| NLP | 怎么理解与生成 | 22–24 | 流水线、HMM、词嵌入、Transformer | Q4 25 分 |
| 未来（本章） | 生成之后怎么办 | 25 | 生成式版图、对齐、局限、AGI | 4–6 分简答 |

备考结论：**58 分计算题集中在中段（概率、值迭代、卷积、HMM/词嵌入），42 分简答遍布首尾。** 本章不产出计算题，它是简答题的「收尾素材库」——问局限、问风险、问未来，都从这三张卡、六条清单、六条路线里取货。

## 查阅

### 关键术语

| 术语 | 中文 | 一句话解释 |
|---|---|---|
| Generative AI | 生成式 AI | 能生成文本、图像、代码、音视频等新内容的模型 |
| LLM | 大语言模型 | 用海量文本预训练、能生成与理解语言的模型 |
| Transformer | 变换器架构 | 2017 年提出，用自注意力并行处理整个序列 |
| Self-attention | 自注意力 | 让每个 token 与序列中所有 token 计算相关权重 |
| Positional encoding | 位置编码 | 给并行输入的 token 补上顺序信息 |
| Self-supervised learning | 自监督学习 | 标签来自数据本身（如下一个词），无需人工标注 |
| Next-word prediction | 下一词预测 | 预训练任务：给定前文，预测下一个 token |
| SFT | 监督微调 | 用「提示词 + 人类答案」教模型模仿回答格式 |
| RLHF | 基于人类反馈的强化学习 | 用人类对答案的排序学习偏好，使模型更有用、诚实、安全 |
| Alignment | 对齐 | 让 AI 做人类想要的事，并保持 helpful/honest/safe |
| Hallucination | 幻觉 | 生成看似合理但不存在的事实、引用或书名 |
| Grounding | 接地 | 把文档、搜索结果、上下文提供给模型以减少幻觉 |
| Prompt engineering | 提示工程 | 设计提示词以稳定获得想要输出的技能 |
| Multimodal | 多模态 | 同时使用文本、图像、音频等多种输入/输出 |
| AGI | 通用人工智能 | 能解决任意人类水平任务的单一智能体 |
| Domain shift | 域偏移 | 训练与测试数据分布不同导致性能下降 |
| Adversarial attack | 对抗攻击 | 用精心构造的输入诱使模型出错 |
| Emergent abilities | 涌现能力 | 规模跨过阈值后突然出现的新能力 |

### 考点

- **高：生成式 AI 特有的三个伦理问题（幻觉 / 版权与数据来源 / 合成内容滥用）**。为什么考：伦理是 2324 Q1b 原题，换成 generative AI 只需换三张卡。怎么答：每张卡「名称 + 机制 + 例子 + 应对」，例子优先哈利波特、Samsung、deepfake。
- **高：AI 的六条局限 + 每条一句例子**。为什么考：4–5 分简答的标准题型。怎么答：事实错误、常识因果、数据依赖、泛化、算力能耗、可解释性；例子用哈利波特、大象冰箱、10,550 GB、domain shift、126 户丹麦家庭、AlphaGo 的「不是人类的棋」。
- **高：ChatGPT 的两阶段训练（预训练 + SFT/RLHF）**。为什么考：解释「为什么会答话又为什么会胡说」。怎么答：下一词预测 → 基座只会续写 → SFT 学格式 → RLHF 学偏好。
- **中：Transformer 相对 RNN 的四个优势**。为什么考：第 24 章核心，也是本章前置。怎么答：并行、长距离依赖、上下文理解、变长序列/训练更快。
- **中：生成式 AI 的应用与 Gartner 四个数字**。为什么考：可能问「企业为什么用、优先投哪里」。怎么答：客户体验 38%、收入 26%、降本 17%、连续性 7%。
- **中：AGI 与未来六条路线**。为什么考：课程收尾的开放题。怎么答：AGI 定义 + DL/IL/RL + 多模态 + 工具 + 专用/通用 + 治理 + 人机协作。
- **低：训练数据表的具体数字**。为什么考：可能让你「读表说结论」，不考逐格记忆。怎么答：记住 GPT-3 753 GB、Gopher 10,550 GB 两个锚点。

### 小测

**1.** 用四步说明 ChatGPT 是怎么从原始文本变成对话助手的，并指出哪一步解决了「只会续写」的问题。

<details><summary>答案</summary>
① Transformer（2017）：自注意力 + 位置编码，并行处理整个序列并捕捉长距离依赖。② 自监督预训练：用数万亿词无标注文本做下一词预测，文本自己给答案，得到基座模型。③ 指令微调与对齐：SFT 用「提示词 + 人类答案」教它模仿回答；RLHF 用人类排序教它偏好 helpful/honest/safe 的回答。④ 产品化：对话界面、系统提示、安全护栏。解决「只会续写」的是第③步——SFT 让它学会「回答问题」而不是「接着列清单」，RLHF 让它学会「答得让人满意」。
</details>

**2.** 为什么「版权」不能直接套用第 04 章的「隐私」答题卡？请写出本章卡 B 的四个要点。

<details><summary>答案</summary>
隐私讲「个人数据被收集、留存、泄露」，权利主体是数据主体；版权讲「训练语料是否获授权、生成结果与训练样本是否相似、输出归谁所有」，权利主体是著作权人，机制不同。卡 B 四句：名称 Copyright and training-data provenance；机制是预训练吃数万亿词网页/书/代码、来源难追溯、输出权属不清；例子是续写受版权保护的小说、模仿某插画师风格；应对是授权数据、记录来源、输出查重、合同约定权属、尊重 opt-out。
</details>

**3.** 写出 AI 的六条局限，每条配一句例子。如果只能写五条，你会删哪一条，为什么？

<details><summary>答案</summary>
① 逻辑与事实错误——哈利波特细节反复改口；② 常识与因果弱——能写大象放进冰箱的步骤，却判断不出大象塞不进冰箱；③ 数据依赖——Gopher 用 10,550 GB，医疗数据却因隐私拿不到；④ 泛化不足——白天晴天训练、夜间雨雪失效；⑤ 算力与能耗——126 户丹麦家庭一年用电；⑥ 可解释性差——AlphaGo 的棋解说「不是人类的棋」。若只写五条，删「常识与因果」：它与第①条在阅卷上最易被视为重复，且课件没有单独一页讲它；保留①③④⑤⑥ 更贴课件。
</details>

**4.** Gartner 的 38/26/17/7 说明什么？如果客户说「我要用生成式 AI 降本 30%」，你怎么用课件的框架回应？

<details><summary>答案</summary>
四个数字是客户体验与留存 38%、收入增长 26%、成本优化 17%、业务连续性 7%，说明多数企业把它当「增长与体验」工具，不是单纯降本。回应三步：① 先问场景——降本是写作、客服还是代码？不同场景指标不同（WER、ROUGE-L、FactX、F1、人类评估）；② 再算总账——推理按 token 计费，训练与能耗是真实成本（126 户家庭/70 万升水/550 吨 CO₂），降本要扣除这些；③ 最后补风险——幻觉、版权、数据泄露（Samsung）都会变成隐性成本，需要接地、核验、权限与留存策略。结论：降本可以谈，但按「体验—成本—风险」三角一起算。
</details>

### 出处

- `课件_11_NLP应用与生成式AI.pdf` 第 3 页：ChatGPT 产品说明（拒绝不当请求、仍可能有害/有偏见）。
- 第 4 页：LLM 训练两阶段（预训练 + 微调）、SFT + RLHF。
- 第 5 页：预训练数据与下一词预测、Word2Vec 滑窗类比、基座只会续写（moon landing 例）。
- 第 6 页：SFT 的提示词 + 人类答案、模仿学习。
- 第 7 页：RLHF 的人类排序、对齐定义（helpful/honest/safe）。
- 第 8–11 页：Transformer、位置编码、编码器—解码器、自注意力。
- 第 13–19 页：哈利波特幻觉演示与五条 takeaway（plausible text、confidently wrong、agreement ≠ correctness、grounding、collaborator）。
- 第 20–22 页：Transformer 相对 RNN 的优势（并行、长距离、上下文、变长、训练快）。
- 第 24 页：模型变大与 "quick learners"、真实世界仍会失手。
- 第 27 页：先发者优势与代价、"There is no free lunch"。
- 第 28–35 页：Customers 页、生成式 AI 时间表（文本/代码/图像/视频）、Gartner 38/26/17/7、行业用例、协作式 UX、评估指标（WER、FactX、ROUGE-L、F1）。
- 第 36–45 页：四类风险、六（七）条原则、偏见（Amazon 2018）、隐私（Samsung 2023）、人类监督（Moffatt v. Air Canada 2024）、内容安全分级。
- `课件_12_AI的局限与未来.pdf` 第 3 页：数据依赖与 GB 表、医疗/灾害数据难获取。
- 第 4 页：可解释性（interpretability/explainability）、AlphaGo 对李世石。
- 第 5 页：泛化与域偏移（domain shift）。
- 第 6 页：算力与资源需求（复杂度、训练时间、分布式、存储、内存、带宽）。
- 第 7 页：能耗（126 户丹麦家庭、70 万升水、550 吨 CO₂）。
- 第 8 页：鲁棒性与安全（对抗攻击、异常输入、隐私、模型安全、基础设施）。
- 第 10–14 页：AGI（2013 DeepMind、RL+DL、DL+IL+RL、CNN→Transformer、connected task distributions）。
- 第 15–20 页：LLM 从 common 到 professional、GPT-4 文本+图像、工具调用、自动驾驶、自然语言编程与提示公式、AI for Science（ClimaX）。
- 页码换算：草稿中的 `<!-- p.NNN -->` 与 PDF 页序一一对应，故上列页码即 PDF 页号。

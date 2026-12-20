# 第22章 NLP导论与经典流水线

> 本章用途：这一章是 Q4 的地基。期末 Q4(a) 直接考一张"经典 NLP 流水线"框图，6 分；Q4(b)(c)(d) 的 HMM、词嵌入、LSTM 也都建立在"文本先被切成词、再被打上标签、再被解析成树"这套流程上。
> 读完你应该能做到三件事：用一句话说清 NLP 是什么；按顺序默写流水线五块，并各配一句英文；看到任何一句歧义句，都能说清它歧义在哪一层。

## 一、什么是 NLP：一句原话，一句人话

课件给的定义有三句，考试写哪句都算对：

- "Study of interaction between computers and human languages."（研究计算机与人类语言之间的交互）
- "NLP = Computer Science + AI + Computational Linguistics."（计算机科学 + 人工智能 + 计算语言学）
- "a field of computer science ... concerned with the interactions between computers and human (natural) languages"

一句自己的解释：**NLP 是把人类那种不精确、靠上下文补全的语言，转换成计算机能操作的符号与结构；反过来，也把结构还原成人能读的话。** 前半句是理解（自然语言理解，Natural Language Understanding, NLU），后半句是生成（Natural Language Generation, NLG）。课件用两个箭头表示这两个方向：computer → human language，human language → computer。

NLP 与通信（Communication）的关系，课件是这样接上的。通信的定义是：

> Communication: intentional exchange of information brought about by the production and perception of signs drawn from shared system of convention.

翻成中文：通信是**有意图**的信息交换，靠**产生和感知**来自**共享约定系统**的符号来完成。这句话里三个加粗的词就是后面所有难点的伏笔——"有意图"对应语用，"感知"对应语音识别与 OCR，"共享约定"对应为什么两个人（或人与机器）知识不共享就会沟通失败。紧接着课件补了两句：语言使我们能够通信（Language enables us to communicate），并且语言与思维紧密相连（intimately tied to thinking）。

至于"为什么现在需要 NLP"，课件给的理由很实用，可以直接当简答题：互联网是巨大且易得的信息源，**但信息主要是非结构化的（unstructured）**；通常简单爬取（scraping）就够了，但有时不够；**NLP 解决的正是把自由文本这种非结构化信息转成结构化形式**。另外，图灵测试（Turing Test）问的就是"计算机能不能骗过人类，让人以为自己在和另一个人通信"，它把"语言能力"当成了智能的代理指标。

## 二、通信的组成与阶段：一条链，七道关口

课件把一次通信拆成七个阶段。前四个在说话人（Speaker, $S$）一侧，后三个在听话人（Hearer, $H$）一侧：

| 阶段 | 谁 | 做什么 | 这一步坏了会怎样 |
|---|---|---|---|
| Intention（意图） | $S$ | 判定存在某个命题 $P$ 值得说给 $H$ | 根本不说话，或说错事 |
| Generation（生成） | $S$ | 把命题 $P$ 规划成话语，即词序列 $W$ | 选词不当，词不达意 |
| Synthesis（合成） | $S$ | 把 $W$ 变成物理实现 $W'$（空气振动、纸上墨迹） | 口齿不清、字迹难辨 |
| Perception（感知） | $H$ | 把 $W'$ 感知为 $W_2$，解码成词（语音识别、OCR） | 听错、认错字（speech recognition errors） |
| Analysis（分析） | $H$ | 推出 $W_2$ 可能的含义 $P_1,\dots,P_n$，含句法、语义、语用三层解释 | 解析不出结构、词义选错 |
| Disambiguation（消歧） | $H$ | 推断说话人想表达的是 $P_i$（理想情况 $P_i=P$） | 选错义项（ambiguous utterance） |
| Incorporation（采纳） | $H$ | 决定信不信 $P_i$，并并入知识库 | 信了假话、或没听进去 |

课件明确列了"通信怎么会出错"（How could communication go wrong）四条：**不真诚（insincerity）、语音识别错误（speech recognition errors）、话语歧义（ambiguous utterance）、语境不同（different contexts）**。把这四条和上表对照着记：不真诚坏在 Intention，识别错误坏在 Perception，歧义坏在 Analysis/Disambiguation，语境不同坏在"共享约定系统"本身——双方的知识库不重叠，同一句话就会解出不同的 $P_i$。这也解释了为什么"共享知识缺失"是通信失败最常见的原因：语言只编码了一部分信息，剩下的靠双方默认共享。

还有一层课件单独讲了：话语行为（Speech act）。说话不只是传递命题，还在完成目标——告知（Inform: "There's a pit in front of you"）、询问（Query: "Can you see the gold?"）、命令（Command: "Pick it up"）、承诺（Promise: "I'll share the gold with you"）、确认（Acknowledge: "OK"）。规划一个话语行为需要知道三样东西：情境（Situation）、语义与句法约定（semantic and syntactic conventions）、以及听话人的目标、知识库和理性程度。这三样恰好就是"为什么机器难以处理语用"的答案。

## 三、语法、形式语言与自然语言

语法（Grammar）的作用，课件一句话：**语法规定复杂消息的组合结构**（specifies the compositional structure of complex messages）。例子举了三个，顺便说明"线性 vs 二维"：语音是线性的、文本是线性的、音乐是二维的。

形式语言（Formal language）与自然语言（Natural language）的对照，是一道很常见的概念题：

| | 形式语言 | 自然语言 |
|---|---|---|
| 定义 | 终结符（terminal symbols）串的集合 | 没有严格定义（no strict definition） |
| 规则 | 严格规则（strict rules） | 无成文规则，靠约定与语感 |
| 例子 | 一阶逻辑（first order logic）、Java | 汉语、丹麦语、英语 |

关键句：一个形式语言就是一个**终结符串的集合**，集合里的每个串都能被该文法分析（analyzed）或生成（generated）。

课件用一个具体例子把"文法"落到地上：Wumpus 世界的词表（lexicon）与文法（grammar）。词表按词类组织成 Noun、Verb、Adjective、Adverb、Pronoun、Name、Article、Preposition、Conjunction、Digit，并且**分成开放类（open class）与封闭类（closed class）**：名词、动词、形容词这些可以不断加新词，是开放类；冠词、介词、连词、代词这些基本不增，是封闭类。

文法规则是这样的（$S$ 是句子，$NP$ 名词短语，$VP$ 动词短语，$PP$ 介词短语）：

```
S  → NP VP                  I + feel a breeze
S  → S Conjunction S        I feel a breeze + and + I smell a wumpus
NP → Pronoun                I
NP → Noun                   pits
NP → Article Noun           the + wumpus
NP → Digit Digit            3 4
NP → NP PP                  the wumpus + to the east
NP → NP RelClause           the wumpus + that is smelly
VP → Verb                   stinks
VP → VP NP                  feel + a breeze
VP → VP Adjective           is + smelly
VP → VP PP                  turn + to the east
VP → VP Adverb              go + ahead
PP → Preposition NP         to + the east
RelClause → that VP         that + is smelly
```

注意这套规则的写法本身就在传递一个观点：**自然语言的句子结构是递归的**——$NP$ 可以套 $NP\ PP$，$S$ 可以接 $S\ Conjunction\ S$，所以有限条规则能生成无限多句子。这也是"文法"能描述语言的根本原因。

有了文法，就能做**语法性判断（grammaticality judgement）**：判断一个串属不属于这个语言。课件给了四个串，正好是一条从"明显不合语法"到"语法对但英语不这么说"的谱：

- `the gold grab the wumpus` —— 不合语法：缺冠词、主谓不一致、词序不对。
- `I smell the wumpus the gold` —— 不合语法：两个名词短语直接并置，没有介词或连词连接。
- `I give the wumpus the gold` —— 合语法：give 允许双宾语（double object）。
- `I donate the wumpus the gold` —— 形式上和上一句同构，但英语不说：donate 不允许双宾语。这说明**"合语法"与"能说"是两件事**：前者是句法问题，后者是词汇本身的搭配限制。【课件未覆盖，补充说明：语言学里把"某个词允不允许某种句式"的约束叫次范畴化（subcategorization），考试只需答出"语法对但英语不这么说"，不必用这个术语。】

课件的落点是：形式语言 $L_1$ 与自然语言 $L_2$ 总有差距，目标是设计文法去匹配自然语言，而**"调整 $L_1$ 使之与 $L_2$ 一致"本身就是一个学习问题（learning problem）**。这句话是后面"为什么转向机器学习"的最早伏笔——规则不是不能写，是写不完。

## 四、句法树：把结构画出来

分析（Parsing）的定义要背原话：**parsing is the process of finding a parse tree for a given input string**——给定一个输入串，找出它的一棵句法树。做法是**从 $S$ 出发，搜索一棵叶子节点串起来正好等于输入串的树**。

句法树（parse tree）的构成：

- **节点（node）**：内部节点是非终结符（non-terminal），即 $S$、$NP$、$VP$、$PP$ 这些短语类；叶子节点是终结符（terminal），即具体的词。
- **边（edge）**：一条边代表一次规则应用，父节点在左边、子节点在右边。例如 $VP\to VP\ NP$ 就是一条从 $VP$ 分出两个孩子的边。
- **根（root）**：整棵树的根固定是 $S$。
- **短语结构（phrase structure）**：一个非终结符连同它支配的整棵子树构成一个**短语（constituent）**。$NP$ 支配 `the wumpus`，就是一个名词短语；$PP$ 支配 `to the east`，就是一个介词短语。

以 `I feel a breeze` 为例，树是这样的：

```
        S
      /   \
    NP     VP
    |     /  \
 Pronoun VP   NP
    |     |   / \
    I   Verb Article Noun
          |     |     |
        feel   a  breeze
```

树的用处，最重要的一条是**表达歧义**：同一个词序列，可以有两棵不同的树。课件给的句法歧义例子是 `The chicken is ready to eat.`——鸡是"吃"的施事（鸡准备吃东西），还是"被吃"的受事（鸡做好了可以吃了）？两棵树的差别就在 `to eat` 挂在哪个节点上。另一个经典例子是 `I ate spaghetti with meatballs`：介词短语 `with meatballs` 挂到 $NP$ 上，意思是"带肉丸的意大利面"；挂到 $VP$ 上，意思是"我用肉丸配着吃意大利面"。课件在讲歧义时还列了 `with salad`、`with abandon`、`with a fork`、`with a friend`，五个补语各有各的附着位置——这就是"一句多树"的直观来源。

## 五、逻辑文法：让语义从规则里长出来

逻辑文法（Logical grammar）的想法只有一句：**把文法规则写成逻辑**（express grammar rules as logic）。对应关系是固定的三条：

| 文法规则 | 逻辑写法 | 读法 |
|---|---|---|
| $X\to YZ$ | $Y(s_1)\wedge Z(s_2)\Rightarrow X(Append(s_1,s_2))$ | 若 $s_1$ 是 $Y$、$s_2$ 是 $Z$，则拼接后是 $X$ |
| $X\to word$ | $X(["word"])$ | 词 `word` 本身就是一个 $X$ |
| $X\to Y\mid Z$ | $Y(s)\Rightarrow X(s)$，$Z(s)\Rightarrow X(s)$ | $Y$ 或 $Z$ 都算 $X$ |

其中 $X(s)$ 的意思是"串 $s$ 可以被解释为一个 $X$"。这三条把"句子怎么组合出来"翻译成了"什么条件下能推出 $X(s)$"，于是语法分析就变成了逻辑推理。

逻辑文法最大的好处是**加约束很方便**。比如要保证主谓一致（number agreement），只要在规则里多带一个参数 $n$：

$$
NP(s_1)\wedge Number(s_1,n)\wedge VP(s_2)\wedge Number(s_2,n)\Rightarrow S(Append(s_1,s_2))
$$

这条规则的意思是：只有当 $NP$ 和 $VP$ 的"数"都是同一个 $n$ 时，才能拼成 $S$。单复数的约束不用另写一段代码，直接长在规则里。

于是得到两个漂亮的结论：

- **分析 = 逻辑推理**。问 `Ask(KB, S(["I" "am" "a" "wumpus"]))`，知识库能推出这句话是 $S$，就说明它合语法；推不出就不合。还可以给规则加额外参数，让推理顺手返回句法结构或语义。
- **生成 = 带未实例化变量的查询**。问 `Ask(KB, S(x))`，$x$ 是变量，知识库会把所有能满足 $S(x)$ 的串枚举出来——这就是"用文法生成句子"。

把这两条合起来看：同一套逻辑规则，正着用是分析，反着用是生成。这也是为什么课件说逻辑文法"容易扩充"——加一条规则，分析和生成同时受益。

## 六、真实语言为什么难：八类现象 + 两类外部困难

课件先把歧义（Ambiguity）定义清楚：**自然语言中同一句话可以有多种读法**（a single utterance can have multiple readings）。然后按层次分四类：词汇歧义（lexical，含一词多义 polysemy）、句法歧义（syntactic）、语义歧义（semantic）、指称歧义（referential）。例子：`bank` 既可以是金融机构也可以是河岸；`Time flies` 既可以是"特殊昆虫的偏好"也可以是"时光飞逝"；还有那句绕口令 `Fall leaves fall and spring leaves spring`。

接着是七类让机器头疼的现象，每一类都配了课件原例，考"举例说明"时挑三个写就够：

| 现象 | 中文 | 课件例子 | 难在哪 |
|---|---|---|---|
| Anaphora | 回指 | "The trophy didn't fit in the suitcase because it was too big." | `it` 指 trophy 还是 suitcase，取决于"太大"的常识 |
| Indexicality | 指示性 | "I'll be back here in an hour." | `I`/`here`/`an hour` 都要靠说话情境才能定值 |
| Vagueness | 模糊 | "It's warm today." | 没有明确阈值，无法判定真假 |
| Discourse structure | 篇章结构 | "Max fell. John pushed him." | 因果方向要靠篇章连贯性推 |
| Metonymy | 转喻 | "Downing Street denied the report."、`I've read Shakespeare` | 用一个名词短语代另一个（地点代机构、作者代作品） |
| Metaphor | 隐喻 | "Prices skyrocketed."、`I've tried killing the process but it won't die` | 字面义完全不成立 |
| Noncompositionality | 非组合性 | "He kicked the bucket."（死了，不是踢桶） | 整体义不等于部分义之和 |

非组合性那一页还给了一串词组：`basketball shoes / baby shoes / alligator shoes / designer shoes / brake shoes`，同一个 `shoes` 在五个搭配里指五种东西；`small moon / large molecule / mere child / alleged murderer / real leather / artificial grass / red book / red pen / red hair / red herring`，形容词的贡献随名词而变。这类现象是"词袋模型"注定失败的根本原因。

除歧义外，课件还列了两类**外部困难**：

**非标准语言（Non-standard language）**：网络用语、新造词（neologisms）、复杂实体名（complex entity names）、短语动词与习语（phrasal verbs/idioms）。这些词在词典里查不到，规则也覆盖不了。

**比英语更复杂的语言（More complex languages than English）**：德语 `Donaudampfschiffahrtsgesellschaftskapitän` 一个词由五个"词"拼成；汉语有五万个不同汉字（读报纸要两三千）；日语有三套书写系统；泰语没有明确的词边界和句子概念（ambiguous word boundaries and sentence concepts）；斯拉夫语系随性、格、时变出不同词形。这一条对中文读者尤其要记——**词边界要由算法自己找**，英语里空格已经替你做了一半分词工作，汉语和泰语都没有这条捷径。

最后是那句态度鲜明的结论：能不能用传统 `If-Then-Else` 规则硬写？**BIG NOPE**。理由是两条：代码库会变得极大极复杂；而且**连对人类来说很平凡的案例都搞不定**。这句话是第十节"转向机器学习"的引子。

## 七、常见 NLP 任务：按难度分三档

课件把任务按难度排成三档，这个分档本身就是考点（问"举出三个 NLP 任务并说明难度"时可以直接用）：

| 难度 | 任务 |
|---|---|
| Easy（易） | 组块分析（Chunking）、词性标注（Part-of-Speech Tagging）、命名实体识别（Named Entity Recognition, NER）、垃圾邮件检测（Spam Detection）、同义词词典（Thesaurus） |
| Medium（中） | 句法分析（Syntactic Parsing）、词义消歧（Word Sense Disambiguation）、情感分析（Sentiment Analysis）、主题建模（Topic Modeling）、信息检索（Information Retrieval） |
| Hard（难） | 机器翻译（Machine Translation）、文本生成（Text Generation）、自动摘要（Automatic Summarization）、问答（Question Answering）、对话接口（Conversational Interfaces） |

分档的逻辑值得说一句：**越靠后，越需要"理解"而不只是"标注"**。词性标注只要求给每个词贴一个标签，局部信息就够；机器翻译要求把整句意义在两种语言间保真地搬过去，还要处理词序、习语、文化差异，所以难。

跨学科任务（Interdisciplinary Tasks）课件只点名了一个：**图像描述（Image Captioning）**——看图生成一句话，同时用计算机视觉和 NLP。这一条常被拿来问"举一个 NLP 与其他领域交叉的任务"。

## 八、经典 NLP 流水线：Q4(a) 的 6 分答题卡

这是本章最该背下来的一块。五块的顺序固定不变：分词（Tokenization）→ 词法（Morphology）→ 句法分析（Parsing）→ 语义分析（Semantic analysis）→ 语用/任务层（Pragmatic）。课件给的图是一条从左到右的链，每个块下面配了一行小字说明；考试把其中两块标成"?"，让你写名称并简述功能。

| 序 | 块名 | 做什么 | 关键操作（2–4 个关键词） | 一句英文可抄 |
|---|---|---|---|---|
| 1 | Tokenization（分词） | 把整段文本切成句子和词 | sentence splitting、word segmentation、token、lemmatize | Tokenization breaks the raw text into sentences and words (tokens) and lemmatizes them into their dictionary form. |
| 2 | Morphology（词法） | 给每个词定词形、词类、实体类别 | POS tagging、stemming、NER | Morphology assigns each token its part of speech, reduces inflected words to stems, and recognises named entities. |
| 3 | Parsing（句法分析） | 给句子分配句法结构 | constituency parsing、dependency parsing、parse tree | Parsing assigns a syntactic structure, usually a constituency or dependency parse tree, to the sentence. |
| 4 | Semantic analysis（语义分析） | 把句子的意思显式表示出来 | word sense disambiguation、coreference resolution、semantic representation | Semantic analysis resolves word senses and coreference so that the meaning of the sentence is represented explicitly. |
| 5 | Pragmatic / task-dependent analysis（语用与任务层） | 结合语境，完成具体任务 | sentiment、intent、dialogue act、context | The final stage interprets the utterance in context and performs the task-dependent step such as sentiment analysis. |

**分值怎么来的（官方答案口径）**：Tokenization 1 分（功能写"把文本切成句子和词，并做 lemmatize"）；Morphology 1 分（功能写"POS tagging、stemming、NER"）；剩下 4 分给**顺序与描述**——也就是说，五块的先后次序写对、每块能补一句人话，比把某一块写得多详细更值钱。所以答题时先按 1→5 编号列出，再各补一句，不要写成一段。

三个补充要点，简答题可以用：

1. **为什么叫"流水线"（pipeline）**：每一块的输出是下一块的输入。分词错了，后面的词性、句法、语义全错。【课件未覆盖，补充说明：这种逐级放大的现象叫**误差累积（error propagation）**，也是流水线后来被端到端深度学习方法取代的原因之一。】
2. **它依赖语言资源库（Language Banks）**：WordNet（本体、语义相似度树）、Penn Treebank（词性、文法规则）、PropBank（语义命题），课件说这样的库"有几十个"。这些库是人工标注的，贵、慢、覆盖有限。
3. **课件原文对应**：图下五行小字依次是 "Break text into sentences and words, lemmatize" / "Part of speech (POS) tagging, stemming, NER" / "Constituency/dependency parsing" / "Coreference resolution, wordsense disambiguation" / "Task-dependent (sentiment, ...)"。背这五行，等于背下了整张图。

## 九、概率视角：一条序列的概率怎么算

课件用天气与情绪的隐马尔可夫模型（Hidden Markov Model, HMM）引出这个式子：

$$
P(\text{sequence})=P(\text{transitions})\times P(\text{emissions})
$$

直观解释：**一条观测序列的概率 = "状态怎么一步步走到下一个状态"的概率 × "每个状态生成当前观测"的概率**。前者叫转移概率（transition probability），刻画状态之间的先后习惯；后者叫发射概率（emission probability），刻画某个状态有多爱吐出某个词。课件展开的式子是

$$
P(\text{sequence})=P(\text{Sunny})\times P(\text{happy}\mid\text{sunny})\times P(\text{Cloudy}\mid\text{sunny})\times P(\text{happy}\mid\text{cloudy})\times P(\text{sunny}\mid\text{Cloudy})\times P(\text{sad}\mid\text{sunny})
$$

读法：先有初始状态的概率，然后每走一步乘一个转移概率，每停留在一个状态就乘一个发射概率。**连乘**这个动作就是"这些事同时发生"的联合概率。

为什么要用概率而不是规则？因为真实语言里几乎没有"唯一正确"的分析。课件在句法分析那一页把这件事说透了：**LPCFG（Lexicalized Probabilistic Context-Free Grammar，词汇化概率上下文无关文法）**给每条文法规则一个概率，于是在多棵合法树里**挑得分最高的那棵**；"词汇化（lexicalized）"是说概率还依赖句子里的关键词；合起来就是"概率 + 词信息共同消解歧义"。这句话可以直接当"LPCFG 是什么"的答案。HMM 的转移/发射表怎么数、Viterbi 怎么递推，留到第 23 章。

## 十、常用方法与为什么转向机器学习

经典做法长什么样，课件用"训练一个 NER 标注器"当例子。任务是判断每个词是 PERSON、LOCATION、DATE 还是 OTHER（课件补充：标签可以更多，比如 MUC-7 有 7 个标签）。做法是**人工设计特征（features）**，课件列了七类：

1. 当前词（current word）；
2. 前一个词、后一个词（context）；
3. 当前词与邻近词的词性标签（POS tags）；
4. 前一个词的 NER 标签；
5. 词的子串特征（如以 `burg` 结尾、含 `oxa`）；
6. 词形（word shape：内部大写、数字、连字符等）；
7. ……以及无穷无尽的其他特征（on and on and on）。

特征怎么变成向量？课件给了词袋模型（Bag of Words）：一个词是**维度等于词典大小的 one-hot 向量**，一句话就是这些向量的叠加（`the dog is on the table` 那页图）。它的毛病课件写得很直白：**维度极高、极其稀疏（high-dimensional and sparse），而且抓不住语义与词形（cannot capture semantics or morphology）**。

于是有了那一页"Problem"：

- 人工设计的特征常常**过度指定（over-specified）、不完整（incomplete）**，设计和验证都极其耗时；
- 往往需要**博士级的领域知识**；
- 研究者**实打实花了几十年**手工造特征；
- 词袋模型高维稀疏，抓不住语义和词形。

结论就是那句反问：**Maybe Deep Learning can help?** 课件在这里给出 Mitchell 的学习定义作为"更好的方法"的判据：

> A computer program is said to learn from experience E with respect to some class of tasks T and performance measure P, if its performance at tasks in T, as measured by P, improves with experience E.

翻成中文：一个程序如果在任务类 $T$ 上的表现 $P$ 随着经验 $E$ 而提升，就说它从 $E$ 中学到了东西。对照着看：经典 NLP 是**人写规则、人选特征**，经验 $E$ 进不来；机器学习是**让 $E$（数据）去调参数**，人只定 $T$ 和 $P$。这就是"为什么转向机器学习"的一句话答案。词向量怎么学、RNN/LSTM 怎么接上，分别在第 23、24 章。

## 查阅

### 关键术语

| 术语 | 中文 | 一句话解释 |
|---|---|---|
| NLP | 自然语言处理 | 研究计算机与人类语言交互的领域，= CS + AI + 计算语言学 |
| NLU / NLG | 自然语言理解 / 生成 | 语言→机器表示 / 机器表示→语言，NLP 的两个方向 |
| Communication | 通信 | 有意图的信息交换，靠产生与感知共享约定系统中的符号达成 |
| Speech act | 话语行为 | 说话同时完成的目标：告知、询问、命令、承诺、确认 |
| Formal language | 形式语言 | 终结符串的集合，每条串都能被文法分析或生成，如 Java、一阶逻辑 |
| Grammar | 文法 | 规定复杂消息组合结构的规则系统 |
| Lexicon | 词表 | 按词类组织的词集合，分开放类与封闭类 |
| Grammaticality judgement | 语法性判断 | 判断一个串是否属于某语言，用于比较形式语言与自然语言 |
| Parse tree | 句法树 | 根为 $S$、内部节点为非终结符、叶子为词的树 |
| Constituent | 短语/成分 | 一个非终结符及其支配的子树 |
| Logical grammar | 逻辑文法 | 把文法规则写成逻辑蕴含，分析=推理、生成=带变量查询 |
| Ambiguity | 歧义 | 同一话语有多种读法：词汇、句法、语义、指称四层 |
| Anaphora | 回指 | 用代词指回文中已引入的实体 |
| Metonymy | 转喻 | 用一个名词短语代指另一个（唐宁街代英国政府） |
| Noncompositionality | 非组合性 | 整体义不等于部分义之和（kick the bucket） |
| Tokenization | 分词 | 把文本切成句子与词并词形还原，流水线第 1 块 |
| Morphology | 词法 | POS 标注、词干提取、NER，流水线第 2 块 |
| LPCFG | 词汇化概率上下文无关文法 | 规则带概率、概率依赖关键词，用来在多棵树中选最优 |
| HMM | 隐马尔可夫模型 | 用转移与发射概率给序列打分，$P=P(\text{transitions})\times P(\text{emissions})$ |
| Bag of Words | 词袋 | 用词典大小的 one-hot 向量表示词，高维稀疏、丢失语序 |

### 考点

- **高**：经典 NLP 流水线五块的名称、顺序与功能（Q4(a)，6 分；Tokenization 与 Morphology 是官方答案里点名的两块）。答法：编号 1–5 + 每块一句英文。
- **高**：通信的七个阶段（Intention → Generation → Synthesis → Perception → Analysis → Disambiguation → Incorporation）与"通信失败的四种方式"。
- **高**：$P(\text{sequence})=P(\text{transitions})\times P(\text{emissions})$ 的含义（Q4(b) 的计算就建立在这个式子上）。
- **中**：歧义的四层分类，以及 anaphora / indexicality / metonymy / metaphor / noncompositionality 各配一个例子。
- **中**：形式语言 vs 自然语言的对照；Wumpus 文法为什么能生成无限句子（递归）。
- **中**：逻辑文法的三条翻译规则，以及"分析=推理、生成=带变量查询"。
- **中**：为什么人工特征不行（过度指定、不完整、耗时、需博士级知识、词袋高维稀疏），以及 Mitchell 的学习定义。
- **低**：NLP 任务的易/中/难三档分类；语言资源库 WordNet / Penn Treebank / PropBank；图像描述作为跨学科任务。

### 小测

**1.** 期末卷给出经典 NLP 流水线框图，两个块标了"?"。写出这两块的名称，并各用一句话说明功能（英文作答）。

<details><summary>答案</summary>
第一块是 **Tokenization**：breaks the raw text into sentences and words (tokens) and lemmatizes them into their dictionary form. 第二块是 **Morphology**：performs POS tagging, stemming and named entity recognition on each token. 其余分给顺序与描述——完整链条是 Tokenization → Morphology → Parsing → Semantic analysis → Pragmatic/task-dependent analysis。
</details>

**2.** 用通信的七阶段解释："我说明天三点在这里见"这句话为什么可能沟通失败？至少给三个不同阶段的失败原因。

<details><summary>答案</summary>
① Generation：选词不当或省略过多；② Synthesis/Perception：语音识别把"三点"听成"三点半"，属 speech recognition errors；③ Analysis/Disambiguation：`这里` 是指示词（indexicality），双方站的位置不同就解出不同的 $P_i$；④ 语境不同（different contexts）/共享知识缺失：双方对"明天"的起算点或"这里"的默认指代不一致。任答三点，每点要落到具体阶段名。
</details>

**3.** `I ate spaghetti with meatballs` 与 `I ate spaghetti with a fork` 的歧义属于哪一层？用句法树解释差别。

<details><summary>答案</summary>
属句法歧义（syntactic ambiguity），因为词义都明确，歧义来自介词短语 `with ...` 的附着位置（PP attachment）。`with meatballs` 倾向于挂到 $NP$（spaghetti）下，构成"带肉丸的意大利面"；`with a fork` 倾向于挂到 $VP$ 下，作工具状语"用叉子吃"。同一个词序列因此对应两棵不同的树：一棵 $PP$ 在 $NP$ 内，一棵 $PP$ 在 $VP$ 下。
</details>

**4.** 为什么"给每条规则加概率"能解决句法歧义？LPCFG 里的 "Lexicalized" 又加了什么？

<details><summary>答案</summary>
歧义句有多棵合法树，PCFG 给每条规则一个概率，整棵树的概率是所用规则概率之积，于是可以选概率最高（最高得分）的那棵树，而不是"合法就都算对"。Lexicalized 指概率还依赖句子中的关键词（head words），因为同一个结构在不同词上有不同偏好，例如某些动词强烈偏好某种补语结构；词信息进一步把歧义压下去。合起来：LPCFG = 概率 + 词信息，共同消解歧义。
</details>

### 出处

- `草稿/010_课件_09_自然语言处理导论.md`：p.006–p.010（通信、语言、图灵测试、话语行为）、p.011–p.015（通信四阶段与七阶段、失败原因）、p.016–p.019（文法、形式语言 vs 自然语言、Wumpus 词表与文法、语法性判断）、p.020（句法树与 parsing）、p.021–p.022（逻辑文法）、p.023–p.030（歧义、回指、指示、转喻、隐喻、非组合性）、p.031–p.038（HMM 与词性标注示例）、p.039–p.042（NLP 定义、常见任务、跨学科任务）、p.043–p.047（歧义分类、非标准语言、复杂语言、If-Then-Else、机器学习）。
- `草稿/011_课件_10_深度学习与NLP.md`：p.003（经典流水线框图与五行说明）、p.004（语言资源库、文本预处理）、p.005–p.009（分词、词频、词干与词形还原、POS/NER、LPCFG）、p.010–p.012（NER 特征、词袋、人工特征的问题）。
- 版式与"答题卡"写法参照 `讲义/第01章_课程地图与拿分策略.md`；Q4(a) 的分值口径见 `往年题_2324期末试卷B答案.pdf`。

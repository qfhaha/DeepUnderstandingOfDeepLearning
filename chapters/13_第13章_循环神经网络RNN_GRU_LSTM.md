# 第 13 章：循环神经网络（RNN / GRU / LSTM）

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 12 章](./12_第12章_迁移学习风格迁移与GANs.md) ｜ [➡️ 下一章：第 14 章](./14_第14章_深度学习伦理与进阶路线.md)

> 📖 **所属课程**：[Mike X Cohen《A Deep Understanding of Deep Learning (with Python intro)》](https://www.udemy.com/course/deeplearning_x/)  
> 📌 **本章范围**：`L214` – `L222`（共 **9 节**） ｜ ⏱️ **累计时长**：2 小时 47 分 45 秒 ｜ 💻 **统计**：9 段 PyTorch/Python 代码 + 9 张架构/张量图示  
> 📂 **对应原课章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM)  
> 🎯 **本章主线**：Sec 24：序列建模与隐藏状态、交替序列与正弦波外推、梯度消失、GRU/LSTM 门控机制与字符级文本生成

---

## 📑 本章课时导航

- [L214. Leveraging sequences in deep learning（在深度学习中利用序列信息）](#l214) `(12:53)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274736)
- [L215. How RNNs work（RNN 的核心工作原理与时间反向传播）](#l215) `(15:14)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274738)
- [L216. The RNN class in PyTorch（PyTorch 中的 `nn.RNN` 类详解与张量维度）](#l216) `(17:44)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274744)
- [L217. Predicting alternating sequences（实战：用 RNN 预测交替符号序列）](#l217) `(19:30)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274746)
- [L218. CodeChallenge: sine wave extrapolation（代码挑战：复合正弦波短期预测与长期外推）](#l218) `(24:49)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274750)
- [L219. More on RNNs: Hidden states, embeddings（深入 RNN：隐藏状态初始化与词嵌入矩阵）](#l219) `(15:51)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274754)
- [L220. GRU and LSTM（门控循环单元 GRU 与长短期记忆网络 LSTM 原理）](#l220) `(23:08)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274756)
- [L221. The LSTM and GRU classes（PyTorch 中的 `nn.LSTM` 与 `nn.GRU` 类实战）](#l221) `(13:26)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274758)
- [L222. Lorem ipsum（里程碑项目：多层 LSTM + Embedding 字符级文本生成）](#l222) `(25:10)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274760)

---

<a id="l214"></a>
### L214. Leveraging sequences in deep learning（在深度学习中利用序列信息）

> 🎬 **课程直达**：[Udemy L214](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274736) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：12:53 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（核心必背 / 概念引入）

#### 📌 核心内容详解

1. **什么是序列（Sequence）？为什么 RNN 与 CNN 一脉相承？**
   - **本质定位**：正如 CNN 是把标准感知机（Perceptron）通过卷积核巧妙拼接以处理**空间相关（Spatial Correlation）** 的图像数据，RNN（Recurrent Neural Network，循环神经网络）同样只是把标准感知机以巧妙的方式拼接起来，专门用于处理**时间/顺序相关（Temporal / Sequential Correlation）** 的数据流。
   - **典型序列数据**：
     - **自然语言**：词序决定语义（如电影《窈窕淑女》经典台词 *"The rain in Spain stays mainly in the [plain]"*，利用上下文顺序即可预测下一个词），随机打乱词序会彻底破坏含义。
     - **音乐**：音符在时间轴上的先后排列构成旋律与和声。
     - **医学与工业时间序列**：如心电图（EKG/ECG）电信号、温度传感器、股票/民调数据等。

2. **RNN 的两大核心任务目标**
   - **预测未来（Forecasting / Extrapolation）**：根据过去已观测的历史序列，预测未来某一时刻的数值或概率分布（如股价、天气、下一个词）。Mike 特别指出：**长期外推（Extrapolation）极其困难**，容易面临精度骤降与误差累积问题。
   - **序列分类（Classification / Categorization）**：不预测未来，而是理解整段序列的内在结构模式并赋予类别标签（例如给定一段文本，判断它是英语 *"I like chocolate"* 还是立陶宛语 *"Man patinka šokoladas"*；或根据心电图判断心律异常）。

3. **序列数据的数值化表示（Representing Sequences as Numbers）**
   - **连续时间序列**：本身已是数值（如各月平均日照时长），只需整理为矩阵并转为 PyTorch Tensor。但时间索引的起点往往具有**人为任意性**（如月份从 1 月、12 月还是 6 月开始计数，取决于领域建模意图）。
   - **文本（字符/词）的四种编码方式对比**：

| 编码方式 | 核心思想 | 优点 | 致命缺陷 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **序号映射（Ordinal Encoding）** | 按字母表或词典位置映射为整数（如 `H→8, E→5`；或 15 万英文词典中的索引） | 极其紧凑，1D 整数序列 | 强行引入不存在的大小/距离关系（如词 348 不比词 234 “大”） | 作为 `nn.Embedding` 的查表索引输入 |
| **词袋模型（Bag of Words, BoW）** | 用 Python 字典统计每个词的出现频次（如 `{'a': 3, 'bag': 2}`） | 易于识别高频停用词与低频词 | **完全丢失时间/词序信息** | 传统文本检索、简单主题分类，不适合标准 RNN |
| **独热编码（One-Hot Encoding）** | 稀疏 0/1 矩阵，每行仅对应类别列为 1（如 `"hello"` 为 `5 × 26` 矩阵） | 简单、无需学习、类别间严格正交 | 维度爆炸（稀疏低效）；**忽略字符/词间的天然相关性**（如 `H` 后接 `E` 远比接 `Q` 常见） | 极小词表或教学演示 |
| **嵌入矩阵（Embeddings Matrix）** | 将离散符号映射为低维稠密可学习向量 | 自动学习语义与共现相关性 | 需要通过梯度下降联合训练 | 现代 NLP 与序列生成标配（详见 L219/L222） |

4. **为什么不能只用 FFN 或 CNN 处理序列？**
```text
模型架构   │ 是否利用顺序信息 │ 是否支持变长输入 │ 跨时间步参数共享 │ 序列建模局限性
───────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────────────────
标准 FFN   │ 否（类似 BoW）   │ 否（长度固定）   │ 否               │ 5词句子和6词句子需训练不同模型
1D CNN     │ 局部顺序         │ 受限于固定长度   │ 是（卷积核滑动） │ 仅适合较简单、固定窗口的局部模式
标准 RNN   │ 是（递归记忆）   │ 是（任意长度）   │ 是（共享 W 矩阵）│ 专为时序依赖定制（长序列需 GRU/LSTM）
```

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：使用 RNN 的三大根本动机——**捕捉序列元素间的时序相关性**、**支持变长序列输入**、**在所有时间步上共享权重参数（Parameter Sharing）**。

> 💡 **【科研与工程思维】**：不要盲目迷信“越复杂越好”。对于长度固定、模式相对简单的局部时序任务，标准 FFN 或 1D CNN 往往也能取得不错效果且训练更快；只有在需要建模动态变长历史依赖时，RNN 家族才真正发挥不可替代的优势。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：直接把 Ordinal 整数（如 `H=8, E=5`）当作连续数值喂给普通线性层是大忌——模型会误以为“字母 Z 的数值是字母 A 的 26 倍”。正确做法是将整数索引送入 `nn.Embedding` 层，或在极简场景下转为 One-Hot 向量。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 本节为纯概念引入课，无独立官方 Notebook；以下为本节三种文本数值化表示的 Python 演示
import torch
import torch.nn.functional as F
from collections import Counter

word = "hello"
sentence = "a bag of words is actually a bag of a few words"

# 1. Ordinal 字符级序号映射 (a=1, ..., z=26)
ordinal = [ord(ch) - ord('a') + 1 for ch in word]
print("Ordinal 编码:", ordinal)  # [8, 5, 12, 12, 15]

# 2. Bag of Words (词袋模型：统计词频，完全丢失顺序)
bow = dict(Counter(sentence.split()))
print("Bag of Words:", bow)      # {'a': 3, 'bag': 2, 'of': 2, ...}

# 3. One-Hot Encoding (5 x 26 稀疏矩阵)
indices = torch.tensor([ord(ch) - ord('a') for ch in word])
one_hot = F.one_hot(indices, num_classes=26)
print("One-Hot 形状:", list(one_hot.shape))  # [5, 26]
```

#### ✅ 复习速记
- **核心对比**：CNN 利用**空间局部相关性**（2D 像素邻域）并共享卷积核；RNN 利用**时间顺序相关性**（1D 序列前后文）并跨时间步共享权重矩阵。
- **面试自测**：为什么 One-Hot 编码在自然语言处理中效果不如 Embedding？答：One-Hot 维度高且极其稀疏，更关键的是任意两个词的 One-Hot 向量内积为 0（严格正交），无法表达词与词之间的语义相似度与共现概率。

---

<a id="l215"></a>
### L215. How RNNs work（RNN 的核心工作原理与时间反向传播）

> 🎬 **课程直达**：[Udemy L215](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274738) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：15:14 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数学原理 / 高频面试）

#### 📌 核心内容详解

1. **RNN 的核心结构：隐藏层的“自我循环（Recurrence）”**
   - 数学本质上与 FFN/CNN 毫无区别，依然是“线性加权组合 + 非线性激活函数”。唯一创新在于增加了一条**从隐藏层指向自身的循环边**，将上一时间步的隐藏状态 `hₜ₋₁` 反馈回当前时间步。
   - **折叠视图（Compact）与按时间展开视图（Unrolled over Time）**：
```text
折叠视图：                         按时间展开视图（t = 0, 1, 2）：
                                       ŷ₀           ŷ₁           ŷ₂
     ŷ                                 ↑ Wₕᵧ        ↑ Wₕᵧ        ↑ Wₕᵧ
     ↑ Wₕᵧ                          ┌─────┐  Wₕₕ ┌─────┐  Wₕₕ ┌─────┐
  ┌─────┐ ──┐                       │ h₀  │ ───→ │ h₁  │ ───→ │ h₂  │
  │  h  │   │ Wₕₕ                   └─────┘      └─────┘      └─────┘
  └─────┘ ←─┘                          ↑ Wᵢₕ        ↑ Wᵢₕ        ↑ Wᵢₕ
     ↑ Wᵢₕ                             x₀           x₁           x₂
     x
```
   - **关键不变量**：在序列的每个时间步 `t = 0, 1, 2, ...`，输入 `xₜ`、隐藏状态 `hₜ`、输出 `ŷₜ` 都在不断变化，但三套权重矩阵 **`Wᵢₕ`（输入→隐藏）、`Wₕₕ`（隐藏→隐藏）、`Wₕᵧ`（隐藏→输出）在所有时间步上完全共享（同一个矩阵）**！

2. **前向传播核心数学公式与拼接写法**
   - 分离写法（便于理解输入与历史状态各有独立权重）：
     - `hₜ = tanh(Wᵢₕ xₜ + Wₕₕ hₜ₋₁ + b)`
     - `ŷₜ = Wₕᵧ hₜ + bᵧ`
   - 拼接写法（文献常见等价形式，将权重矩阵与向量沿特征维拼接）：
     - `hₜ = tanh([Wᵢₕ, Wₕₕ] · [xₜ ; hₜ₋₁] + b)`
   - **激活函数选择**：标准 RNN 内部默认使用 `tanh`（输出范围 `(-1, 1)`，零均值），而在 GRU/LSTM 中还会引入 `sigmoid` 作为门控开关。

3. **三大经典输入-输出拓扑范式（Design Choices）**
   - **多对多（Many-to-Many）**：每个时间步都有输入和输出（如机器翻译、词性标注）。
   - **多对一（Many-to-One）**：输入整个序列，仅在最后一个时间步输出单个结果（如文本语种分类、情感分析）。
   - **自回归生成式（Autoregressive / Generative）**：将上一时间步的输出 `ŷₜ` 反馈作为下一时间步的输入 `xₜ₊₁`（如给一个起始音符，循环生成整首古典音乐）。

4. **权重矩阵尺寸推导（课堂随堂测验）**
   - 规则：**权重矩阵形状始终为 `[输出单元数, 输入单元数]`**。
   - 若输入特征数 `input_size = 9`，隐藏单元数 `hidden_size = 16`，输出单元数 `output_size = 1`：
     - `Wᵢₕ` 形状：`[16, 9]`
     - `Wₕₕ` 形状：**`[16, 16]`（必然是方阵 `N × N`）**
     - `Wₕᵧ` 形状：`[1, 16]`

5. **多层堆叠的深度 RNN（Deep / Multi-layer RNN）**
   - 隐藏状态采用双下标 `hₜ,ₗ`（`t` 表示时间步，`l` 表示垂直堆叠的层号 `0, 1, ...`）。
   - 每一层拥有自己独立的跨时间步共享矩阵 `Wₕₕ⁽ˡ⁾`，以及层间传递矩阵 `W⁽ˡ⁻¹→ˡ⁾`。参数量迅速增长，因此深度 RNN 需要大量训练数据。

6. **时间反向传播（BPTT）与梯度消失/爆炸（Vanishing / Exploding Gradients）**
   - **BPTT（Backpropagation Through Time）**：Mike 幽默吐槽这个名字容易让人误以为“梯度在时间中倒流”，实质上只是沿着展开后的计算图用链式法则求偏导，更新同一组共享权重以供下一次前向传播使用。
   - **为什么标准 RNN 无法处理长序列？**
     - 反向传播时，梯度需要连续多次乘以**同一个权重矩阵 `Wₕₕ`**（以及 `tanh` 的导数）。
     - 若 `Wₕₕ` 的特征值/权重偏小，连乘后梯度指数级趋近于 0（**梯度消失**），导致模型**只对近期输入敏感，彻底遗忘远期输入**；若偏大则指数级发散（**梯度爆炸**）。
     - **为什么 CNN/FFN 常用的归一化/正则化技巧在 RNN 中难以根治此问题？** 因为所有时间步共享同一个 `Wₕₕ`，在某一步强行重缩放会影响所有其他步的计算。
   - **引出下文**：短序列/简单模式（类比信号处理中的短滞后 AR 自回归模型）用标准 RNN 绰绰有余；长序列与复杂依赖必须升级为 **GRU** 或 **LSTM**。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：标准 RNN 只有三套共享权重（`Wᵢₕ`、`Wₕₕ`、`Wₕᵧ`），其中 `Wₕₕ` 必定是 `[hidden_size, hidden_size]` 的方阵；跨时间步连乘同一个 `Wₕₕ` 正是导致梯度消失/爆炸与“短期记忆偏置”的数学根源。

> 🎯 **【高频面试】**：**为什么 RNN 容易发生梯度消失或梯度爆炸，且比 CNN 更难用简单方法缓解？**
> 答：在 BPTT 展开的计算图中，远期时间步的梯度包含 `∏ (∂hₖ / ∂hₖ₋₁)`，其中每一步都乘以**完全相同的循环权重矩阵 `Wₕₕ`** 与 `tanh'`（最大值仅 1，饱和区趋近 0）。这相当于矩阵的 `T` 次幂 `(Wₕₕ)ᵀ`：最大奇异值 `< 1` 时指数衰减为 0（梯度消失），`> 1` 时指数爆炸。由于参数跨时间步强绑定，无法像深度 CNN 那样对每一层独立做权重缩放或残差跳跃，需借助梯度裁剪 `torch.nn.utils.clip_grad_norm_`（防爆炸）与门控机制 GRU/LSTM（防消失）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：切勿混淆 **时间步长度（`seq_len`）** 与 **网络深度（`num_layers`）**！时间步是横向展开的序列长度（共享同一套 `Wₕₕ`），而 `num_layers` 是纵向堆叠的隐藏层数（每层有各自独立的 `Wᵢₕ_l*` 和 `Wₕₕ_l*`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 本节为理论推导课，无独立官方 Notebook；以下用 PyTorch 精确验证 L215 单步公式与权重维度 [16, 9] / [16, 16] / [1, 16]
import torch

input_size, hidden_size, output_size = 9, 16, 1

# 权重矩阵维度：[输出单元数, 输入单元数]
W_ih = torch.randn(hidden_size, input_size)    # [16, 9]
W_hh = torch.randn(hidden_size, hidden_size)   # [16, 16]（必为方阵）
W_hy = torch.randn(output_size, hidden_size)   # [1, 16]
b_h  = torch.zeros(hidden_size)                # [16]
b_y  = torch.zeros(output_size)                # [1]

# 模拟 t=0, 1, 2 三个时间步的前向传播（共享同一套 W）
h_t = torch.zeros(hidden_size)                 # 初始隐藏状态 h_{-1} = 0
for t in range(3):
    x_t = torch.randn(input_size)              # 当前时间步输入 [9]
    h_t = torch.tanh(W_ih @ x_t + W_hh @ h_t + b_h)  # [16]
    y_t = W_hy @ h_t + b_y                           # [1]
    print(f"Step t={t} | h_t shape: {list(h_t.shape)} | y_t: {y_t.item():.4f}")
```

#### ✅ 复习速记
- **公式默写**：`hₜ = tanh(Wᵢₕ xₜ + Wₕₕ hₜ₋₁ + b)`，所有时间步共享 `Wᵢₕ` 与 `Wₕₕ`。
- **尺寸口诀**：`Wᵢₕ` 为 `[H, I]`，`Wₕₕ` 为 `[H, H]`（方阵），`Wₕᵧ` 为 `[O, H]`。
- **核心缺陷**：标准 RNN 因 BPTT 连乘同一 `Wₕₕ` 易发生梯度消失，导致“记住近期、遗忘远期”。

---

<a id="l216"></a>
### L216. The RNN class in PyTorch（PyTorch 中的 `nn.RNN` 类详解与张量维度）

> 🎬 **课程直达**：[Udemy L216](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274744) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：17:44 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战 / 高频面试）

#### 📌 核心内容详解

1. **序列数据切分与三大输入维度辨析**
   - **重叠滑窗切分（Overlapping Snippets）**：将长序列切成重叠的短片段（如 `[0,1,2,3] → 4`、`[1,2,3,4] → 5`），类似数据增强，能显著增加可学习的训练样本数。
   - **单通道 vs 多通道数据组织（核心易混淆点！）**：
     - **单通道示例（数字序列预测）**：`input_size = 1`（只有 1 个特征通道），每次取 4 个点作为窗口（`seqlength = 4`），同时送入 2 条窗口样本（`batchsize = 2`），对应 2 个数值目标 `y`（用 `MSELoss`）。
     - **多通道示例（临床糖尿病预测）**：同时采集“血糖”和“血浆胰岛素”2 个生理指标（`input_size = 2`），每 10 分钟测一次取 4 个时间点（`seqlength = 4`），1 个病人的片段就是 `2 × 4` 矩阵（`batchsize = 1`），目标为 0/1 分类标签（用 `BCEWithLogitsLoss`）。若要 `batchsize = 2`，必须扩充为 3D 张量！

2. **PyTorch `nn.RNN` 张量维度约定：`batch_first=False`（默认）vs `batch_first=True`（必背！）**
```text
默认 batch_first=False（PyTorch 默认）：
───────────────────────────────────────────────────────────────────────────────
输入 X       : [seq_len,    batch_size, input_size ]                  如 [5, 2, 9]
初始隐藏 h₀  : [num_layers * num_directions, batch_size, hidden_size] 如 [1, 2, 16]
                    │
                    ▼  y, h_n = nn.RNN(X, h₀)
输出 y       : [seq_len,    batch_size, num_directions * hidden_size] 如 [5, 2, 16]
末态隐藏 h_n : [num_layers * num_directions, batch_size, hidden_size] 如 [1, 2, 16]

当设置 batch_first=True 时：
───────────────────────────────────────────────────────────────────────────────
输入 X       : [batch_size, seq_len,    input_size ]                  如 [2, 5, 9]
输出 y       : [batch_size, seq_len,    num_directions * hidden_size] 如 [2, 5, 16]
★ 关键铁律 ★ : h₀ 与 h_n（及 LSTM 的 c₀/c_n）维度始终为
               [num_layers * num_directions, batch_size, hidden_size]，不随 batch_first 改变！
（注：单向 RNN 中 num_directions = 1；若 bidirectional=True 则 num_directions = 2）
```
   - **重要特性验证**：如果不传入第二个参数 `hidden`（即 `rnn(X)`），PyTorch 会**自动默认初始化全零隐藏状态**。Mike 用 `h1 - h2` 全部等于 `0` 实证了 `rnn(X, zeros)` 与 `rnn(X)` 完全等价。

3. **`nn.RNN` 核心参数与默认配置**
   - `nn.RNN(input_size, hidden_size, num_layers=1, nonlinearity='tanh', bias=True)`
   - 通常只需指定前 2~3 个参数：`input_size`（语言任务常为 1 或嵌入维度，多传感器任务为传感器数）、`hidden_size`（隐藏单元宽度）、`num_layers`（垂直堆叠层数）。

4. **模型参数命名规律（`l0` 彩蛋解析）**
   - 遍历 `rnn.named_parameters()` 可看到：
     - `weight_ih_l0`：`[16, 9]`（第 0 层输入→隐藏权重）
     - `weight_hh_l0`：`[16, 16]`（第 0 层隐藏→隐藏权重）
     - `bias_ih_l0` / `bias_hh_l0`：`[16]`
   - 其中 `l0` 是字母 `l`（layer）加数字 `0`，代表第 0 层隐藏层。若 `num_layers = 3`，则会出现 `l0`、`l1`、`l2` 三套权重，且 `l1`/`l2` 的 `weight_ih` 形状为 `[hidden_size, hidden_size]`。

5. **完整 `RNNnet` 网络搭建范式**
   - `nn.RNN` 本身只输出隐藏层的激活值 `y`（维度 `hidden_size`），**不是最终任务预测值**！
   - 必须在 `nn.RNN` 之后接一个全连接层 `self.out = nn.Linear(num_hidden, 1)`（或 `num_classes`），将每个时间步的隐藏向量映射为最终输出 `o`（形状 `[seq_len, batch_size, 1]`）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：PyTorch 中 `nn.RNN` 的默认输入形状是 **`[seq_len, batch_size, input_size]`** （序列长度在最前，而非像 CNN/FFN 那样 `batch_size` 在最前！）。如果习惯把 batch 放第一维，实例化时可显式传入 `batch_first=True`。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **切勿混淆 `y` 和 `h`**：`y, h = self.rnn(x)` 返回的 `y` 是**所有时间步的最后一层输出**（默认形状 `[seq_len, batch, num_directions * hidden]`），而 `h` 是**最后一个时间步的所有层隐藏状态**（始终为 `[num_layers * num_directions, batch, hidden]`）。在单向（`bidirectional=False`）且 `batch_first=False` 时，`y[-1]`（顶层最后时间步）与 `h[-1]`（最后时间步顶层）数值完全一致（无论 `num_layers` 为几）。
> 2. **`batch_first=True` 不改变隐藏态维度**：设置 `batch_first=True` 仅将输入 `X` 和输出 `y` 的第 0、1 维变为 `[batch, seq_len, ...]`，但 `h₀` / `h_n`（及 LSTM 的 `c₀` / `c_n`）的 `batch_size` 始终位于第 1 维 `[num_layers * num_directions, batch, hidden_size]`！
> 3. **警惕全局变量耦合与设备不一致**：官方演示代码 `RNNnet.forward` 中 `torch.zeros(self.num_layers, batchsize, self.num_hidden)` 直接引用了外部全局变量 `batchsize` 且未指定 `device`，实战中应写为 `torch.zeros(..., device=x.device, dtype=x.dtype)` 或直接省略 `hidden`（让 PyTorch 自动在同设备上全零初始化）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: RNN/DUDL_RNN_intro2RNN.ipynb
import torch
import torch.nn as nn

# 1. 定义 RNN 超参数并实例化
input_size  = 9   # 特征通道数（如 9 个营销渠道 / 传感器）
hidden_size = 16  # 隐藏层单元数
num_layers  = 1   # 垂直堆叠的隐藏层数
rnn = nn.RNN(input_size, hidden_size, num_layers, nonlinearity='tanh', bias=True)

# 2. 构造模拟输入并检查张量形状（默认 batch_first=False）
seqlength, batchsize = 5, 2
X = torch.rand(seqlength, batchsize, input_size)      # [5, 2, 9]
hidden = torch.zeros(num_layers, batchsize, hidden_size)  # [1, 2, 16]

y, h1 = rnn(X, hidden)
y, h2 = rnn(X)  # 省略 hidden 时默认全零初始化，(h1 - h2) 全为 0
print(f'Input: {list(X.shape)} | Hidden: {list(h1.shape)} | Output: {list(y.shape)}')

# 3. 检查内部权重矩阵维度（验证 weight_ih_l0=[16,9], weight_hh_l0=[16,16]）
for name, param in rnn.named_parameters():
    if 'weight' in name:
        print(f'{name} has size {list(param.shape)}')

# 4. 构建完整 RNN 网络（RNN 层 + 线性输出层）
class RNNnet(nn.Module):
    def __init__(self, input_size, num_hidden, num_layers):
        super().__init__()
        self.input_size = input_size
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_size, num_hidden, num_layers)
        self.out = nn.Linear(num_hidden, 1)  # 将隐藏态映射为标量预测

    def forward(self, x):
        # x: [seq_len, batch_size, input_size]
        hidden = torch.zeros(self.num_layers, x.shape[1], self.num_hidden, device=x.device, dtype=x.dtype)
        y, hidden = self.rnn(x, hidden)  # y: [seq_len, batch, num_hidden]
        o = self.out(y)                  # o: [seq_len, batch, 1]
        return o, hidden

net = RNNnet(input_size, hidden_size, num_layers)
y_target = torch.rand(seqlength, batchsize, 1)
yHat, h = net(X)
loss = nn.MSELoss()(yHat, y_target)
```

#### ✅ 复习速记
- **维度铁律**：默认（`batch_first=False`）输入 `[seq_len, batch, input_size]`、输出 `[seq_len, batch, num_directions * hidden_size]`；`batch_first=True` 时仅 `X` 和 `y` 交换前两维，隐藏态 `h_n` 始终为 `[num_layers * num_directions, batch, hidden_size]`。
- **默认行为**：不传初始隐藏态 `h₀` 时，`nn.RNN(X)` 自动以全零初始化。
- **架构组成**：`nn.RNN` 仅提取时序特征，实际预测必须后接 `nn.Linear(hidden_size, output_size)`。

---

<a id="l217"></a>
### L217. Predicting alternating sequences（实战：用 RNN 预测交替符号序列）

> 🎬 **课程直达**：[Udemy L217](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274746) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：19:30 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（PyTorch实战 / 科研思维 / 避坑指南）

#### 📌 核心内容详解

1. **合成数据集设计（Controlled Synthetic Data）**
   - 生成长度 `N = 50` 的一维时间序列：`data[i] = torch.rand(1) * (-1)**i`。
   - **规律特点**：幅值是 `(0, 1)` 之间完全不可预测的随机数，但**正负号严格交替**（偶数位为正，奇数位为负）。
   - **建模任务**：采用滑窗 `seqlength = 9`、`batchsize = 1`、`input_size = 1`、`num_hidden = 5`、`num_layers = 1`，输入连续 9 个点 `data[t : t+9]`，预测第 10 个点 `data[t+9]` 的正负号。

2. **Many-to-One（多对一）改造技巧**
   - `net(X)` 输出的 `yHat` 形状是 `[seqlength, 1, 1]`（即 `[9, 1, 1]`），包含 9 个时间步的预测值。
   - 我们只需要基于完整 9 步上下文对下一个点的单点预测，因此只取最后一个时间步： **`finalValue = yHat[-1]`** （形状 `[1, 1]`），再与真实标签 `y = data[timei + seqlength].view(1, 1)` 计算 `MSELoss`。
   - **关键细节**：必须用 `.view(seqlength, 1, 1)` 把 1D 切片升维成 3D 张量，否则 PyTorch 会报维度不匹配错误（类似 CNN 中为灰度图补单通道维度）。

3. **训练动态与可视化评估（三大经典洞察）**
   - **训练现象**：使用 `SGD(lr=0.001)` 训练 30 个 Epoch，符号准确率（Sign Accuracy）常经历数个 Epoch 在 50% 随机水平徘徊后**突然跃升至 100%**（不同随机初始化收敛快慢差异很大，有时 1 个 Epoch 就学会，有时需 18~19 个 Epoch）。
   - **起始空白区（`seqlength` 偏移）**：模型至少需要前 9 个点才能做出第一个预测（索引 9），因此索引 `0~8` **没有任何预测值**！
     - 评估准确率必须从 `seqlength:` 开始切片：`truesign[seqlength:] == predsign[seqlength:]`。
     - 绘图时预测数组 `yHat` 应初始化为 **`np.nan`** 而非 `0`，否则前 9 个点会画成一条看似“模型预测为 0”的误导性直线！
   - **辛普森悖论（Simpson's Paradox）警示**：
     - 将真实值 `data` 与预测值 `yHat` 做散点图并计算皮尔逊相关系数，得到高达 **`r ≈ 0.80`** 的强相关！
     - 但仔细观察散点图：数据分裂为第一象限和第三象限的两个独立点云团，**在每个团内部完全没有相关性**（因为幅值是纯随机的，模型只学对了正负号！）。如果不画散点图而盲目相信 `r = 0.8`，就会得出“模型精准预测了随机数值”的荒谬结论。

4. **泛化能力测试：符号翻转检验（Flipped Signs Test）**
   - **核心科学问题**：模型究竟是学会了“**交替规律**（下一个值的符号与前一个相反）”，还是死记硬背了训练集的固定相位（偶数位正、奇数位负）？
   - **对照实验**：生成全新测试序列 `newdata[i] = torch.rand(1) * (-1)**(i+1)`（相位完全翻转，首项为负），**不重新训练**直接推理。
   - **实证结果**：符号准确率依然高达 **100%**！证明 RNN 真正学到了相对交替规则而非死记绝对位置。
   - **隐藏态与权重检查**：可视化 5 个隐藏单元的激活轨迹 `h`，发现它们也呈现出清晰的正负交替振荡；检查 `weight_ih_l0` 柱状图，确认多个权重均非零（不是仅靠单个神经元硬撑）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：在 PyTorch 中实现 **Many-to-One** 序列预测的标准写法是取输出张量的最后一个时间步 `finalValue = yHat[-1]`；同时预测缓冲区务必用 `np.nan` 初始化，计算指标务必跳过前 `seqlength` 个热身点。

> 💡 **【科研与工程思维】**：
> 1. **警惕统计指标陷阱（辛普森悖论）**：高相关系数 `r ≈ 0.8` 可能是两个无相关子群体拼接产生的假象，**永远要可视化预测散点图与误差分布**！
> 2. **设计“反相位”测试验证真泛化**：用符号整体翻转的新序列测试，一针见血地区分“死记硬背位置”与“学会内在规律”。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **1D 切片必须升维**：`data[t:t+seqlength]` 是 1D 向量 `[9]`，送入 `nn.RNN` 前必须 `.view(seqlength, 1, 1)` 变为 `[seq_len, batch, input_size]`。
> 2. **提取 NumPy 标量要 `.detach()`**：计算准确率或记录隐藏态 `h` 时，若张量带有计算图梯度（`requires_grad=True`），必须先 `.detach().numpy()`，否则 PyTorch 会直接抛出 `RuntimeError`。
> 3. **注意本节代码中的一个隐藏细节**：循环外虽然写了 `hidden_state = torch.zeros(...)`，但 `net(X)` 的 `forward` 并未接收 `hidden_state`，因此每次滑窗片段实际上都是从全零隐状态独立推理的（L218 会展示如何显式传递并 `detach` 隐藏状态）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: RNN/DUDL_RNN_altSequences.ipynb
import torch
import torch.nn as nn
import numpy as np

# 1. 生成长度 N=50 的随机幅值、正负交替序列
N = 50
data = torch.zeros(N)
for i in range(N):
    data[i] = torch.rand(1) * (-1)**i

# 2. 定义极简 RNN 模型
class rnnnet(nn.Module):
    def __init__(self, input_size, num_hidden, num_layers):
        super().__init__()
        self.rnn = nn.RNN(input_size, num_hidden, num_layers)
        self.out = nn.Linear(num_hidden, 1)

    def forward(self, x):
        y, hidden = self.rnn(x)  # 隐式全零初始化隐藏状态
        y = self.out(y)          # [seqlength, batchsize, 1]
        return y, hidden

# 3. 超参数与训练配置
input_size, num_hidden, num_layers = 1, 5, 1
seqlength, batchsize = 9, 1
numepochs = 30

net = rnnnet(input_size, num_hidden, num_layers)
lossfun = nn.MSELoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.001)

# 4. 滑窗训练循环（Many-to-One：仅取 yHat[-1] 计算损失）
for epochi in range(numepochs):
    seglosses, segacc = [], []
    for timei in range(N - seqlength):
        X = data[timei : timei + seqlength].view(seqlength, 1, 1)  # [9, 1, 1]
        y = data[timei + seqlength].view(1, 1)                     # [1, 1]

        yHat, hidden_state = net(X)
        finalValue = yHat[-1]            # 仅取最后一个时间步输出 [1, 1]
        loss = lossfun(finalValue, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        seglosses.append(loss.item())
        truesign = np.sign(torch.squeeze(y).numpy())
        predsign = np.sign(torch.squeeze(finalValue).detach().numpy())
        segacc.append(100 * (truesign == predsign))

# 5. 泛化验证：生成相位翻转的新序列（不重新训练，直接推理）
newdata = torch.zeros(N)
for i in range(N):
    newdata[i] = torch.rand(1) * (-1)**(i + 1)

yHat_test = np.full(N, np.nan)  # 初始化为 NaN，避免前 seqlength 个点误导
net.eval()
with torch.inference_mode():
    for timei in range(N - seqlength):
        X = newdata[timei : timei + seqlength].view(seqlength, 1, 1)
        yy, hh = net(X)
        yHat_test[timei + seqlength] = yy[-1].item()

signaccuracy = 100 * np.mean(np.sign(newdata.numpy())[seqlength:] == np.sign(yHat_test)[seqlength:])
print(f"相位翻转测试集符号准确率: {signaccuracy:.2f}%")
```

#### ✅ 复习速记
- **Many-to-One 切片**：`yHat[-1]` 取最后时间步预测；`truesign[seqlength:]` 跳过无预测的前导窗口。
- **科学验证思维**：用 `(-1)**(i+1)` 翻转相位验证模型是否真正学会“交替逻辑”，并通过散点图识别高相关系数背后的辛普森悖论。

---

<a id="l218"></a>
### L218. CodeChallenge: sine wave extrapolation（代码挑战：复合正弦波短期预测与长期外推）

> 🎬 **课程直达**：[Udemy L218](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274750) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：24:49 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 实验探究 / PyTorch实战）

#### 📌 核心内容详解

1. **任务设定：从符号序列到连续非线性波形**
   - 构造平滑但非纯正弦的复合周期信号：`data = sin(t + cos(t))`，其中 `t ∈ [0, 30π]`，离散采样 `N = 500` 个点（余弦嵌套在正弦内部产生独特的“顶部宽平台、底部尖波谷”波形）。
   - 网络结构调整：`num_hidden = 9`，`seqlength = 30`，`num_layers = 1`，`SGD(lr=0.001)` 训练 30 个 Epoch，采用 `MSELoss`。
   - **隐藏状态显式传递与截断**：`forward(self, x, h)` 显式接收上一步的隐藏状态 `h`，并在返回时调用 **`hidden.detach()`** （阻断跨片段反向传播，避免 PyTorch 报计算图已被释放的错，这就是工程中经典的截断时间反向传播 Truncated BPTT 思想）。

2. **关键超参数直觉：采样率 `N` 与窗口长度 `seqlength` 的耦合**
   - Mike 提出了一个极佳的共情视角：“想象你是一个住在网络里的小人，每次只能看到 `seqlength` 个点，你能看懂这个波形的规律吗？”
   - 当 `N = 500`（高采样率）时，`seqlength = 30` 仅覆盖不到 1 个完整周期（勉强及格线）；而若降采样到 `N = 200`，同样 `seqlength = 30` 就能覆盖 2.5 个完整周期！
   - **结论**：`seqlength` 没有放之四海而皆准的教科书公式，必须结合信号的**有效采样率与特征周期**可视化决定。

3. **三大核心对照实验与震撼发现**

| 实验组 | 测试方式 / 数据构造 | 预测机制 | 实验结果与相关性 | 深层原因剖析 |
| :--- | :--- | :--- | :--- | :--- |
| **实验 1：训练集单步预测** | 原波形 `sin(t + cos(t))`，`t ∈ [0, 30π]` | 给定真实前 30 点，预测第 31 点 | 极度贴合，`r ≈ 0.99+`（无辛普森悖论） | 模型已充分拟合局部平滑走势 |
| **实验 2A：不同频率测试（橙色组）** | 同公式，但 `t ∈ [0, 10π]`（500 点，变化更慢/频率改变） | 单步短期预测（Short-term） | 表现惊艳，`r ≈ 0.99+`（仅极小尾部微偏） | 波形高度平滑，相邻点强相关 |
| **实验 2B：不同函数测试（红色组）** | 改公式为 `sin(t + sin(t))`，`t ∈ [0, 30π]` | 单步短期预测（Short-term） | 依然极度精准，`r ≈ 0.99+` | **模型并未真正“理解全局公式”，而是学会了沿当前切线/平滑轨迹外推下一步！** |
| **实验 3：长期自回归外推（2N 点）** | 前 `N` 点用真实数据，后 `N` 点将**模型自己的预测值拼回输入窗口**循环预测 | 自回归多步外推（Long-term） | **严重失真**：虽保留一定周期振荡，但频率错乱、丢失顶部长平台与尖波谷；多次重跑甚至可能**衰减坍缩为 0**！ | 误差在闭环反馈中不断累积放大（Exposure Bias / Error Accumulation） |

4. **自回归长期外推（Long-term Extrapolation）数据流图示**
```text
真实历史区间 [0 .. N-1]                自回归外推区间 [N .. 2N-1]
┌───────────────────────────┐          ┌──────────────────────────────────┐
│ x₀, x₁, ..., x_{N-30}..x_{N-1} ──→ 预测 ŷ_N ──→ 拼回窗口 ──→ 预测 ŷ_{N+1} ...
└───────────────────────────┘          └──────────────────────────────────┘
  （超过 seqlength=30 步后，输入窗口 100% 全部由模型自己的历史预测值组成！）
```

5. **隐藏状态与权重观察**
   - 隐藏单元的激活曲线呈现多种相位/导数般的周期特征（其中一条曲线甚至形似心电图或波形的导数）。
   - 未加任何 L1/L2 正则化时，部分运行中 `weight_ih_l0` 呈现自然稀疏（若干权重趋近于 0），说明 9 个隐藏单元可能略有过剩；但重跑后稀疏度会变化，**不可仅凭单次运行就盲目剪枝**，需多次重复实验确认。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**短期单步预测（1-step forecasting）与长期自回归外推（multi-step extrapolation）是完全不同难度的两件事！** 对于平滑连续时间序列，单步预测往往很容易拿到 `r > 0.99` 的高分（只需顺着局部趋势延续即可），但一旦进入无真实值纠正的闭环自回归，微小误差就会滚雪球般摧毁频率与波形结构。

> 💡 **【科研与工程思维】**：如果你在时间序列项目（如量化金融、负荷预测）中看到单步预测 `R² = 0.99`，**千万不要立刻庆祝**！很可能模型只是学了一个“明天约等于今天 + 一点惯性”的偷懒平滑器（Naive Persistence / Local Extrapolation）。检验模型是否真正掌握系统动力学的试金石，是**多步闭环自回归外推**！

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **跨滑窗传递隐藏状态必须 `.detach()`**：在 `forward` 中返回 `hidden.detach()`，切断本次片段与上次片段的反向传播梯度链，否则第二次 `loss.backward()` 会直接触发 `RuntimeError: Trying to backward through the graph a second time`。
> 2. **外推缓冲区必须用 `torch.zeros(2*N)` 而非 `np.zeros`**：因为外推循环中要把 `yHat[timei : timei+seqlength]` 直接 `.view(seqlength, 1, 1)` 喂回 PyTorch 模型，保持为 Tensor 可避免反复在 NumPy 与 Tensor 间拷贝转换。
> 3. **工程训练标配**：在较长序列（如 `seqlength >= 30`）训练循环中，推荐配合 `optimizer.zero_grad(set_to_none=True)` 与 `torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)` 防止梯度爆炸，推理阶段务必先切 `net.eval()` 并使用 `torch.inference_mode()`（或 `torch.no_grad()`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: RNN/DUDL_RNN_codeChallenge_SineExtrapolate.ipynb
import torch
import torch.nn as nn
import numpy as np

# 1. 生成复合正弦波数据 sin(t + cos(t))
N = 500
time = torch.linspace(0, 30 * np.pi, N)
data = torch.sin(time + torch.cos(time))

# 2. 超参数与带显式隐藏态传递的模型定义
input_size, num_hidden, num_layers = 1, 9, 1
seqlength, batchsize = 30, 1

class rnnnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(input_size, num_hidden, num_layers)
        self.out = nn.Linear(num_hidden, 1)

    def forward(self, x, h):
        y, hidden = self.rnn(x, h)  # 显式传入上一步的隐藏态 h（首次为 None）
        y = self.out(y)
        # 关键：必须 detach() 切断跨片段计算图，防止二次 backward 报错！
        return y, hidden.detach()

# 3. 训练模型（30 Epochs）
net = rnnnet()
lossfun = nn.MSELoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.001)

for epochi in range(30):
    hiddenstate = None  # 每个 epoch 开始重置隐藏态
    for timei in range(N - seqlength):
        X = data[timei : timei + seqlength].view(seqlength, 1, 1)
        y = data[timei + seqlength].view(1, 1)

        yHat, hiddenstate = net(X, hiddenstate)
        loss = lossfun(yHat[-1], y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)  # 防止长序列梯度爆炸
        optimizer.step()

# 4. 长期自回归外推（2N 长度：后 N 点完全基于模型自身预测值递归生成）
yHat_extrap = torch.zeros(2 * N)  # 注意：使用 torch.zeros 而非 np.zeros
yHat_extrap[:N] = data            # 前半段填入真实历史数据
h = None

net.eval()
with torch.inference_mode():  # 等价于更高效的 torch.no_grad()
    for timei in range(2 * N - seqlength):
        X = yHat_extrap[timei : timei + seqlength].view(seqlength, 1, 1)
        yy, h = net(X, h)
        # 当 timei + seqlength >= N 时，写入预测值供后续滑窗读取
        if timei + seqlength >= N:
            yHat_extrap[timei + seqlength] = yy[-1].item()
```

#### ✅ 复习速记
- **核心对比**：单步预测在改频率、改函数后仍高达 `r > 0.99`，证明 RNN 极擅长捕捉局部平滑连续性；而长期闭环外推会因误差累积导致频率漂移或坍缩归零。
- **工程必背**：跨时间段复用 `hidden` 时，务必返回 `hidden.detach()` 实现截断反向传播，并在每个新 Epoch 开始时重置 `hiddenstate = None`。

---

<a id="l219"></a>
### L219. More on RNNs: Hidden states, embeddings（深入 RNN：隐藏状态初始化与词嵌入矩阵）

> 🎬 **课程直达**：[Udemy L219](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274754) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：15:51 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数学原理 / 高频面试）

#### 📌 核心内容详解

1. **隐藏状态（Hidden State）的本质与可解释性**
   - **本质**：听起来很科幻的 “Hidden State”，其实就是**隐藏层神经元的激活输出值 `hₜ`**。因为循环边不断把 `hₜ` 反馈给同一个隐藏层，所以在每个时间步 `t`，权重矩阵 `Wₕₕ` 不变，但状态向量 `hₜ` 持续演化，携带着历史序列的压缩记忆。
   - **可解释性取决于数据类型**：
     - **物理连续时间序列**（如温度、正弦波）：数值本身有物理意义，隐藏态曲线往往保留周期、导数等可解释特征（如 L217/L218 所见）。
     - **离散文本符号**（如字母/单词索引）：索引数字本身是人为任意编号（如 `4532` 与 `"hello"` 无内在数值大小关系），因此隐藏态数值通常无法直接肉眼解释。

2. **为什么每条新序列开始时必须将隐藏状态初始化为全零？**
   - 回顾核心方程：`hₜ = tanh(Wᵢₕ xₜ + Wₕₕ hₜ₋₁ + b)`。
   - 在首个时间步 `t = 0` 时，并不存在 `h₋₁`。将 `h₋₁` 设为**全零矩阵 `0`**，矩阵乘法 `Wₕₕ · 0 = 0` 会干净地抹除历史项，保证新序列的首个元素仅依据当前输入 `x₀` 计算，**不会混入上一条无关序列残留的记忆污染**。
   - **极其关键的区分（严禁混淆！）**：
     - ✅ **重置隐藏状态 `h₀ = 0`**：每处理一条全新独立序列（或新 Epoch 开始）时重置。
     - ❌ **绝不重置权重矩阵 `Wᵢₕ / Wₕₕ`**：权重是跨序列、跨 Epoch 通过反向传播持续累积学习的知识，永远不能清零！
   - **拓展**：工程中绝大多数情况采用全零初始化；少数研究也会尝试随机初始化，甚至将初始隐藏态 `h₀` 设为可学习参数，但后者调优困难、实践中较少使用。

3. **词/字符嵌入矩阵（Embeddings Matrix）的核心原理**
   - **One-Hot 编码的根本痛点**：虽然简单、无需训练且任意两个符号严格正交（相关系数恒为 `0`），但正交性恰恰抹杀了语言中的天然关联（如英文中 `h` 后面出现 `e` 的概率远高于 `q`；词层面 `"keyboard"` 和 `"computer"` 语义高度相关，One-Hot 内积却为 `0`）。
   - **Embedding 矩阵的构造与语义几何**：
```text
以 4 个字母映射到 3 维稠密嵌入向量为例（embedding_dim = 3 是超参数）：
        Dim 0   Dim 1   Dim 2
  t  [  0.82,   0.45,  -0.12 ]  ←─┐ t 与 h 向量高度相似（英文中常共现 "th"）
  h  [  0.79,   0.48,  -0.10 ]  ←─┘
  e  [  0.51,   0.30,   0.15 ]  ←── 与 t/h 有一定相关性
  q  [ -0.90,  -0.65,   0.88 ]  ←── 与 t/h 截然不同（极少紧邻出现）
```
   - **四大核心特征**：
     1. **稠密非稀疏（Dense）**：每个维度均为连续实数（可正可负，不必为整数），维度 `d` 远小于词表大小（如 10 维~1000 维，为可调超参数）。
     2. **语义与共现编码**：语义相近或常共同出现的符号，其嵌入向量在空间中夹角更小、相关性更高。
     3. **生成与采样基础**：可根据向量相关性/模型输出转化为概率分布（如 `t` 之后 `h` 占 80%、`e` 占 19%、`q` 占 1%）进行概率生成。
     4. **如何学到？** Embedding 矩阵**本质上就是一个普通的可学习权重矩阵（线性层）**！在 PyTorch 中，`nn.Embedding(num_embeddings, embedding_dim)` 只是对 `nn.Linear` 做了查表（Lookup）封装，省去了先转 One-Hot 再做稀疏矩阵乘法的开销，其数值完全通过反向传播与梯度下降端到端联合学得。
   - **高阶分析价值**：训练好的 Embedding 矩阵蕴含了语料的统计与语义结构，可通过 **PCA（主成分分析）**、**MDS（多维缩放）** 或聚类算法将其投影到 2D/3D 空间进行可视化分析（L222 将实战演示）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**`nn.Embedding` 在数学上严格等价于“One-Hot 向量 × 无偏置线性层 `nn.Linear`”**，只不过把耗时的稀疏矩阵乘法优化成了 `O(1)` 的按行索引查表操作，且该矩阵随网络一起通过反向传播更新。

> 🎯 **【高频面试】**：**为什么在 RNN 中每条新序列开始时要重置 `hidden state`，但不能重置 `weights`？FFN 和 CNN 为什么不需要这一步？**
> 答：`hidden state` 存储的是**当前这一条特定序列的短期动态记忆**，不重置会导致上一条序列的尾部状态污染下一条新序列的开头；而 `weights` 存储的是**整个数据集的通用规律**，必须持续更新保留。FFN/CNN 没有跨样本的时间循环边，每次前向传播都会直接覆盖隐藏层激活值，因此不存在状态残留问题。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：`nn.Embedding` 接收的输入张量必须是**整数索引类型（`torch.long` / `int64`）**，如果误传 `float32` 张量，PyTorch 会直接报 `RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 本节为概念深度解析课，无独立官方 Notebook；以下验证 nn.Embedding 等价于 One-Hot + nn.Linear 查表
import torch
import torch.nn as nn
import torch.nn.functional as F

vocab_size = 4   # 假设词表含 4 个字母: {0:'t', 1:'h', 2:'e', 3:'q'}
embed_dim  = 3   # 每个字母映射到 3 维稠密向量

# 1. 创建 Embedding 层（本质是 [vocab_size, embed_dim] 的可学习权重矩阵）
emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)

# 2. 输入整数索引（必须为 torch.long）
indices = torch.tensor([0, 1, 2], dtype=torch.long)  # "the"
out_emb = emb(indices)                               # [3, 3]

# 3. 验证与 One-Hot × 权重矩阵完全等价
one_hot = F.one_hot(indices, num_classes=vocab_size).float()  # [3, 4]
out_linear = one_hot @ emb.weight                             # [3, 4] @ [4, 3] -> [3, 3]

print("最大数值差异:", (out_emb - out_linear).abs().max().item())  # 0.0
```

#### ✅ 复习速记
- **隐藏态原则**：新序列开始归零 `h₀`（防串扰），永不清零 `W`（保记忆）。
- **Embedding 本质**：低维、稠密、可微分的语义查表矩阵；克服了 One-Hot 稀疏且正交的致命缺陷。

---

<a id="l220"></a>
### L220. GRU and LSTM（门控循环单元 GRU 与长短期记忆网络 LSTM 原理）

> 🎬 **课程直达**：[Udemy L220](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274756) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：23:08 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数学原理 / 高频面试）

#### 📌 核心内容详解

1. **什么是“门（Gate）”？**
   - 门听起来神秘，本质上只是 **`sigmoid` 激活函数 `σ(z) = 1 / (1 + e⁻ᶻ)`**！
   - `sigmoid` 的输出严格落在 `(0, 1)` 区间，且大多数非零输入会被迅速推向接近 `0` 或接近 `1`。
   - 将门控向量与某个特征向量做**逐元素相乘（Hadamard 积 `⊙`）**：接近 `0` 的通道被**关闭/遗忘（Switch off）**，接近 `1` 的通道被**放行/保留（Preserve）**。

2. **GRU（Gated Recurrent Unit，门控循环单元）深度拆解**
   - **核心思想**：不引入额外的细胞状态，仅通过**重置门 `rₜ`** 和**更新门 `zₜ`** 动态决定哪些历史信息该丢弃、哪些新信息该平滑融入当前隐藏状态。
   - **内部数据流图示与四步方程（`⊙` 表示逐元素乘，严格对应 PyTorch `nn.GRU` 约定）**：
```text
hₜ₋₁ ───────┬───────→ (×) ───────────────────────────────────→ (+) ──→ hₜ
            │          ↑                                        ↑
            │          │ zₜ                                    (×)
            │          │                                      ↗   ↖
            │          ├───────────────→ [1 - zₜ] ───────────┘     │ nₜ
            │          │                                           │
            │      ┌───────┐      ┌───────┐                  ┌──────────┐
            │      │ σ(zₜ) │      │ σ(rₜ) │──→ (×) ─────────→│ tanh(nₜ) │
            │      └───────┘      └───────┘     ↑            └──────────┘
            │          ↑              ↑         │ (hₜ₋₁)          ↑
hₜ₋₁, xₜ ───┴──────────┴──────────────┴─────────┘                 │
xₜ ───────────────────────────────────────────────────────────────┘
```
     1. **重置门（Reset Gate）**：`rₜ = σ(Wᵢᵣ xₜ + Wₕᵣ hₜ₋₁ + bᵣ)` —— 学习需要丢弃多少过去的历史状态。
     2. **更新门（Update Gate）**：`zₜ = σ(Wᵢᵤ xₜ + Wₕᵤ hₜ₋₁ + bᵤ)` —— 与重置门公式同构、权重独立，决定保留旧状态与引入新状态的混合比例。
     3. **候选隐藏状态（Candidate Hidden State）**：`nₜ = tanh(Wᵢₙ xₜ + rₜ ⊙ (Wₕₙ hₜ₋₁) + bₙ)` —— 注意这里是 **`tanh`**（输出 `(-1, 1)`），**不是门**，而是承载新语义信息的候选提案；`rₜ` 负责先过滤历史状态。
     4. **最终隐藏状态更新**：`hₜ = (1 - zₜ) ⊙ nₜ + zₜ ⊙ hₜ₋₁` —— 避免隐藏状态剧烈震荡，实现旧记忆与新提案的加权平滑融合（注：Cho et al. 2014 原论文写作 `(1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ nₜ`，与 PyTorch 的 `zₜ ↔ 1 - zₜ` 完全等价）。

3. **LSTM（Long Short-Term Memory，长短期记忆网络）深度拆解**
   - **核心突破**：在隐藏状态 `hₜ`（短期工作记忆）之外，专门开辟一条贯穿所有时间步的**细胞状态高速公路 `cₜ`（Cell State，长期记忆主干道）**。因此每个 LSTM 单元有 **3 个输入（`xₜ, hₜ₋₁, cₜ₋₁`）** 和 **2 个状态输出（`hₜ, cₜ`）**。
   - **内部结构与六步方程**：
```text
cₜ₋₁ ──────────────────(×)───────────────(+)──────────────────────────→ cₜ (长期记忆主干道)
                        ↑                 ↑                              │
                        │ fₜ              │ (iₜ ⊙ gₜ)                    ↓
                        │                (×)                          [tanh]
                        │               ↗   ↖                            │
                  ┌─────────┐   ┌─────────┐ ┌─────────┐   ┌─────────┐    ↓
                  │ σ (fₜ)  │   │ σ (iₜ)  │ │tanh (gₜ)│   │ σ (oₜ)  │──→(×)──→ hₜ
                  └─────────┘   └─────────┘ └─────────┘   └─────────┘
                       ↑             ↑           ↑             ↑
hₜ₋₁, xₜ ──────────────┴─────────────┴───────────┴─────────────┘
```
     1. **遗忘门（Forget Gate）**：`fₜ = σ(Wᵢf xₜ + Wₕf hₜ₋₁ + bf)` —— 决定从 `cₜ₋₁` 中抹除哪些过时信息（Mike 举了个绝妙例子：遇到虚词 `"the"` 时 `f ≈ 0` 可迅速忘掉；遇到人名 `"Mike"` 时 `f ≈ 1` 应长期记住）。
     2. **输入门（Input Gate）**：`iₜ = σ(Wᵢᵢ xₜ + Wₕᵢ hₜ₋₁ + bᵢ)` —— 决定当前新信息有多少比例值得写入长期记忆。
     3. **细胞候选门（Cell Gate / `c̃ₜ`）**：`gₜ = tanh(Wᵢg xₜ + Wₕg hₜ₋₁ + bg)` —— 使用 `tanh` 生成真正待写入的候选内容（PyTorch 文档中记作 `gₜ`）。
     4. **输出门（Output Gate）**：`oₜ = σ(Wᵢₒ xₜ + Wₕₒ hₜ₋₁ + bₒ)` —— 决定把长期记忆 `cₜ` 的哪些部分暴露给当前步输出 `hₜ`。
     5. **长期细胞状态更新**：`cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ` —— **核心加法路径**！梯度可沿 `cₜ → cₜ₋₁` 畅通无阻地回传，极大缓解梯度消失！
     6. **短期隐藏状态输出**：`hₜ = oₜ ⊙ tanh(cₜ)`。
   - **Mike 的四句话极简直觉总结**：一个 LSTM 单元在每一步同时做 4 件事——① 决定**忘掉**什么过去（`fₜ`）；② 决定**记住**什么现在（`iₜ, gₜ`）；③ 更新**长期书面档案**（`cₜ`）；④ 制定**当前输出/下一步计划**（`oₜ, hₜ`）。

4. **RNN / GRU / LSTM 三大架构横向对比与前沿延伸**

| 维度 | 标准 RNN | GRU（门控循环单元） | LSTM（长短期记忆网络） |
| :--- | :--- | :--- | :--- |
| **内部状态数** | 1 个（`hₜ`） | 1 个（`hₜ`） | **2 个（`hₜ` 短期 + `cₜ` 长期）** |
| **门控/权重组数** | 1 组（`1×H`） | **3 组（`3×H`：`r, z, n`）** | **4 组（`4×H`：`i, f, g, o`）** |
| **长程依赖能力** | 弱（易梯度消失） | 较强（适合中长序列） | **最强（独立细胞状态主干道）** |
| **训练速度与数据需求** | 最快、数据需求少 | 较快、易扩展、参数比 LSTM 少 25% | 最慢、参数最多、需大量数据 |
| **典型适用场景** | 短序列、简单局部模式 | 中等长度序列、算力/数据受限场景 | 长文本、复杂跨距依赖序列 |

- **变体与前沿展望**：LSTM 也有简化变体（如将遗忘门与输入门耦合，令 `iₜ = 1 - fₜ`，向 GRU 靠拢以减少参数）；此外 Mike 也引出了颠覆现代 NLP 的 **Transformer** 架构（代表作如 GPT-3），通过自注意力机制直接捕捉全局关键词与上下文关联。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：GRU 和 LSTM 没有任何超出线性代数与 `sigmoid`/`tanh` 的新数学！它们之所以强大，完全源于**用 `sigmoid` 门控 + 加法残差式状态更新（`cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ`）**，为远期梯度开辟了不经过连乘 `Wₕₕ` 的“高速公路”。

> 🎯 **【高频面试】**：**LSTM 为什么能缓解标准 RNN 的梯度消失问题？**
> 答：标准 RNN 的状态更新是纯乘法+非线性嵌套 `hₜ = tanh(Wₕₕ hₜ₋₁ + ...)`，反向传播必然连乘 `Wₕₕ` 与 `tanh'`；而 LSTM 的细胞状态更新是**加法结构** `cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ`，其对前一步细胞状态的偏导为 `∂cₜ / ∂cₜ₋₁ = fₜ`（外加高阶间接项）。只要网络学到让遗忘门 `fₜ ≈ 1`，梯度就能几乎无衰减地穿越几十上百个时间步！

> 💡 **【科研与工程思维】**：GRU 和 LSTM 的具体连线方式并非某种“自然界唯一真理”，而是研究者通过海量消融实验筛选出来的最优结构。工程选型时，可先用 GRU 快速验证基线，若存在超长距离依赖且数据充足再换 LSTM（或在现代 NLP 场景直接评估 Transformer）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 本节为理论与门控机制详解课，无独立官方 Notebook（PyTorch API 实战见 L221）
# 以下为单步 LSTM 核心门控方程的极简 PyTorch 等价实现，直观对应课堂六大公式
import torch

def lstm_step(x_t, h_prev, c_prev, W_ih, W_hh, b_ih, b_hh):
    """
    x_t: [batch, I] | h_prev, c_prev: [batch, H]
    W_ih: [4H, I]   | W_hh: [4H, H]  (按 PyTorch 顺序拼接 i, f, g, o)
    """
    # 一次矩阵乘法同时算出 4 个门控的线性项（等价于分别乘 4 个矩阵）
    gates = x_t @ W_ih.T + b_ih + h_prev @ W_hh.T + b_hh  # [batch, 4H]
    i_t, f_t, g_t, o_t = gates.chunk(4, dim=1)            # 均分为 4 份 [batch, H]

    i_t = torch.sigmoid(i_t)  # 输入门：记住多少新信息
    f_t = torch.sigmoid(f_t)  # 遗忘门：保留多少旧记忆
    g_t = torch.tanh(g_t)     # 细胞候选：新信息内容 (-1, 1)
    o_t = torch.sigmoid(o_t)  # 输出门：暴露多少长期记忆

    c_t = f_t * c_prev + i_t * g_t   # 长期细胞状态更新（加法高速路）
    h_t = o_t * torch.tanh(c_t)      # 短期隐藏状态输出
    return h_t, c_t
```

#### ✅ 复习速记
- **门控本质**：`sigmoid` 输出 `(0, 1)` 逐元素相乘即为门；`tanh` 输出 `(-1, 1)` 负责表示候选信息。
- **数量记忆**：标准 RNN = `1` 组权重；GRU = `3` 组（`r, z, n`），1 个状态（`h`）；LSTM = `4` 组（`i, f, g, o`），2 个状态（`h, c`）。

---

<a id="l221"></a>
### L221. The LSTM and GRU classes（PyTorch 中的 `nn.LSTM` 与 `nn.GRU` 类实战）

> 🎬 **课程直达**：[Udemy L221](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274758) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：13:26 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战 / 高频面试）

#### 📌 核心内容详解

1. **无缝迁移：`nn.LSTM` / `nn.GRU` 与 `nn.RNN` 的高度一致性**
   - Mike 直接复制 L216 的 `DUDL_RNN_intro2RNN.ipynb`，仅做极少量修改就完成了 `nn.LSTM` 和 `nn.GRU` 的切换——说明在 PyTorch 中三者 API 高度统一（因为 LSTM 和 GRU 本质上都属于 RNN 家族，很多工程代码里甚至直接把属性命名为 `self.rnn = nn.LSTM(...)`）。
   - **细微参数差异**：`nn.LSTM` 和 `nn.GRU` **没有 `nonlinearity` 参数**，因为它们内部门控固定使用 `sigmoid` 和 `tanh`，不可随意替换。

2. **`nn.LSTM` 与 `nn.RNN` / `nn.GRU` 的唯一核心 API 差异：状态元组 `(H, C)`**
```text
模型类   │ 输入状态参数            │ 返回值格式            │ 内部权重第一维（H=16, I=9）
─────────┼─────────────────────────┼───────────────────────┼─────────────────────────────
nn.RNN   │ 单张量 H                │ y, h_n                │ 1×16 = 16  → [16, 9] / [16, 16]
nn.GRU   │ 单张量 H（无细胞状态）  │ y, h_n                │ 3×16 = 48  → [48, 9] / [48, 16]
nn.LSTM  │ 二元组 (H, C)           │ y, (h_n, c_n)         │ 4×16 = 64  → [64, 9] / [64, 16]
```
   - 其中 `H` 和 `C` 的张量形状完全相同，通用形式始终为 **`[num_layers * num_directions, batch_size, hidden_size]`**（本例单向 `num_directions=1, num_layers=2, batchsize=2, hidden_size=16` → `[2, 2, 16]`；**即使设置 `batch_first=True`，`H` 和 `C` 的第 0 维也依然是 `num_layers * num_directions`、`batch_size` 始终在第 1 维**）。
   - **经典报错演示**：若给 `lstm(X, H)` 只传单个张量 `H` 而非二元组 `(H, C)`，PyTorch 会立即报错（`Expected hidden[0] size ...`）。
   - 若不传初始状态（直接调用 `self.lstm(x)`），PyTorch 同样自动默认初始化全零的 `(H, C)` 元组。

3. **权重矩阵尺寸揭秘（高频面试/课堂随堂测验！）**
   - 当 `input_size = 9`、`hidden_size = 16`、`num_layers = 2` 时，打印 `named_parameters()`：
     - **`nn.LSTM` 权重尺寸**：
       - `weight_ih_l0`: **`[64, 9]`**（`64 = 4 × 16`！PyTorch 为极致计算效率，将 `i, f, g, o` 四个门控的权重矩阵沿第 0 维**拼接成一个大矩阵**做单次 GEMM 矩阵乘法！）
       - `weight_hh_l0`: `[64, 16]`
       - `weight_ih_l1`: `[64, 16]`（第 1 层的输入来自第 0 层的 16 维隐藏输出，而非 9 维原始输入！）
       - `weight_hh_l1`: `[64, 16]`
     - **`nn.GRU` 权重尺寸**：
       - `weight_ih_l0`: **`[48, 9]`**（`48 = 3 × 16`！拼接了重置门 `r`、更新门 `z`、候选态 `n` 三个权重矩阵！）
       - `weight_hh_l0`: `[48, 16]`
       - `weight_ih_l1`: `[48, 16]`，`weight_hh_l1`: `[48, 16]`
   - **实用 Python 技巧**：`f'{p[0]:>20}'` 使用右对齐格式化，让不同长度的参数名与张量尺寸整齐列印。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：记住 PyTorch 权重拼接倍数规律——**RNN = `1 × H`、GRU = `3 × H`、LSTM = `4 × H`**！这不仅解释了为什么打印出来的参数矩阵是 `[48, 9]` 和 `[64, 9]`，也能帮你一眼算出循环网络的总参数量。

> 🎯 **【高频面试】**：**给定 `nn.LSTM(input_size=9, hidden_size=16, num_layers=2)`，它的 `weight_ih_l0` 和 `weight_ih_l1` 形状分别是多少？为什么？**
> 答：`weight_ih_l0` 为 `[64, 9]`，`weight_ih_l1` 为 `[64, 16]`。第一维 `64 = 4 × 16` 是因为 PyTorch 把 LSTM 的 4 个门（输入门、遗忘门、候选细胞、输出门）权重垂直拼接以加速矩阵运算；第 0 层接收 `9` 维原始特征，而第 1 层接收第 0 层的 `16` 维隐藏输出。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：从 `nn.RNN` / `nn.GRU` 切换到 `nn.LSTM` 时，最容易踩的两个坑：
> 1. 传入隐藏态忘记打包成元组 `(H, C)`；
> 2. 截断反向传播时直接写 `hidden.detach()` 会报 `'tuple' object has no attribute 'detach'`——LSTM 必须分别 detach 元组里的两个张量：`(hidden[0].detach(), hidden[1].detach())`（L222 会用到）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: RNN/DUDL_RNN_LSTMGRU.ipynb
import torch
import torch.nn as nn

input_size, hidden_size, num_layers = 9, 16, 2
seqlength, batchsize = 5, 2

# ==================== 1. nn.LSTM 实例与状态元组 ====================
lstm = nn.LSTM(input_size, hidden_size, num_layers)

X = torch.rand(seqlength, batchsize, input_size)      # [5, 2, 9]
H = torch.zeros(num_layers, batchsize, hidden_size)   # [2, 2, 16] 隐藏状态
C = torch.zeros(num_layers, batchsize, hidden_size)   # [2, 2, 16] 细胞状态
hiddeninputs = (H, C)                                 # LSTM 必须传入二元组！

y, h = lstm(X, hiddeninputs)
print(f'LSTM Output: {list(y.shape)} | H: {list(h[0].shape)} | C: {list(h[1].shape)}')

# 打印 LSTM 权重尺寸：weight_ih_l0=[64, 9], weight_hh_l0=[64, 16], weight_ih_l1=[64, 16]
for name, param in lstm.named_parameters():
    if 'weight' in name:
        print(f'{name:>15} has size {list(param.shape)}')

# ==================== 2. 完整 LSTMnet 封装 ====================
class LSTMnet(nn.Module):
    def __init__(self, input_size, num_hidden, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size, num_hidden, num_layers)
        self.out  = nn.Linear(num_hidden, 1)

    def forward(self, x):
        y, hidden = self.lstm(x)  # 省略初始状态时自动全零初始化 (H, C)
        o = self.out(y)           # [seqlength, batchsize, 1]
        return o, hidden

net = LSTMnet(input_size, hidden_size, num_layers)
yHat, h = net(X)
loss = nn.MSELoss()(yHat, torch.rand(seqlength, batchsize, 1))

# ==================== 3. nn.GRU 实例（无细胞状态 C） ====================
gru = nn.GRU(input_size, hidden_size, num_layers)
y_gru, h_gru = gru(X, H)  # 直接传入单张量 H，无需元组！
print(f'GRU  Output: {list(y_gru.shape)} | H: {list(h_gru.shape)}')

# 打印 GRU 权重尺寸：weight_ih_l0=[48, 9], weight_hh_l0=[48, 16] (48 = 3 * 16)
for name, param in gru.named_parameters():
    if 'weight' in name:
        print(f'{name:>15} has size {list(param.shape)}')
```

#### ✅ 复习速记
- **API 差异**：`nn.LSTM` 收发二元组 `(H, C)`；`nn.GRU` 与 `nn.RNN` 收发单张量 `H`。
- **尺寸速算**：`weight_ih_l0` 形状分别为 `[H, I]`（RNN）、`[3H, I]`（GRU）、`[4H, I]`（LSTM）。

---

<a id="l222"></a>
### L222. Lorem ipsum（里程碑项目：多层 LSTM + Embedding 字符级文本生成）

> 🎬 **课程直达**：[Udemy L222](https://www.udemy.com/course/deeplearning_x/learn/lecture/29274760) ｜ 📂 **所属章节**：Section 24: RNNs (Recurrent Neural Networks) (and GRU/LSTM) ｜ ⏱️ **时长**：25:10 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（里程碑项目 / PyTorch实战 / 核心必背）

#### 📌 核心内容详解

1. **项目目标与文本预处理流水线**
   - **任务**：使用经典拉丁文排版占位文本 *Lorem ipsum* 训练一个**字符级语言模型（Character-Level Language Model）**，并在 GPU 上运行，最终给定单个种子字符即可自回归生成逼真的类 *Lorem ipsum* 新文本。
   - **字符词表与双向映射表**：
     1. 统一转为小写 `text.lower()` 以简化词表规模（不区分大小写）。
     2. 用 `set(text)` 提取所有唯一字符（包含空格与标点，有趣的是该拉丁语料中恰好不含 `k`、`y`、`z`，共约 26~28 个唯一字符）。
     3. 建立两个互逆 Python 字典：`letter2number`（字符 → 整数索引）和 `number2letter`（整数索引 → 字符）。具体编号顺序完全任意，**只要双向严格一致即可**。
     4. 将整篇文本转化为 1D 整数 Tensor `data`（`dtype=torch.long`）。

2. **三层深度 LSTM + Embedding 网络架构**
```text
字符索引 X [seq_len, 1] (GPU, torch.long)
       │
       ▼  nn.Embedding(vocab_size, embed_dim)   ← 课堂设为方阵 [V, V]（embed_dim 实为可调超参）
稠密词嵌入 [seq_len, 1, embed_dim]
       │
       ▼  nn.LSTM(embed_dim, hidden_size=512, num_layers=3)
顶层隐藏序列 [seq_len, 1, 512]   +   状态元组 (h_n, c_n) 各 [3, 1, 512]（返回时双双 detach）
       │
       ▼  nn.Linear(512, vocab_size)
字符 logits [seq_len, 1, vocab_size]  →  nn.CrossEntropyLoss（内置 Softmax）
```
   - **规模与超参数**：`hidden_size = 512`、`num_layers = 3`、`seqlength = 80`、`numepochs = 10`、`Adam` 优化器、`CrossEntropyLoss`，移至 CUDA GPU 训练约 13 分钟（若用 CPU 预计需 25~30 分钟以上），10 个 Epoch 后 Loss 平稳收敛至渐近线。

3. **核心训练范式：右移一位的下一字符预测（Next-Character Prediction）**
   - 逐字符滑窗截取：
     - 输入序列：`X = data[i : i + seqlength]`
     - 目标序列：**`y = data[i + 1 : i + seqlength + 1]`**（与 `X` 等长，但**整体向右平移 1 个字符**！）
   - 这样在每个时间步 `t`，模型都在根据前文预测下一个字符 `t+1` 的类别概率分布（Many-to-Many 训练）。

4. **自回归文本生成（Autoregressive Generation）：贪心解码 vs 概率采样**
   - **种子初始化**：给定单个起始字母（如 `'q'`），转为 `[1, 1]` 的 GPU 整数张量送入已训练模型，初始化空状态 `h = None`。
   - **循环生成 200 个字符**：每一步拿到模型输出的 `vocab_size` 维 logits，取最大值索引（`argmax`）查表 `number2letter` 拼到结果字符串，并把该新字符作为下一步输入、同时持续传递隐藏态元组 `h`。
   - **确定性贪心解码（Greedy Decoding）现象**：
     - 同一启动字符 `'q'` 每次运行生成的 200 字符**完全一模一样**（因为权重固定且 `argmax` 无随机性）。
     - 一旦把种子字符从 `'q'` 改为 `'x'`，第一步输出改变并引发**级联效应（Cascade）**，整段 200 字符彻底变成全新文本！
   - **拓展（随机采样）**：若希望同一启动词每次生成不同内容，可对 logits 做 `Softmax` 转为概率分布，再按概率多项式采样（如 `torch.multinomial`）。

5. **训练后表征分析：隐藏态与嵌入矩阵的 PCA 特征谱**
   - **隐藏态可视化**：由于字符索引是任意整数，512 维隐藏态曲线无法直接肉眼解释。
   - **Embedding 矩阵分析**：
     - 直接看训练前后的 `[V, V]` 矩阵热力图依然像随机噪声；
     - 但计算字符嵌入向量两两之间的**相关系数矩阵（Correlation Matrix）** 并进行**特征值分解 / PCA 碎石图（Eigen-spectrum / Scree Plot）** 后，惊人地发现：字母 `n` 与 `e` 的嵌入向量高度相关，而 `n` 与句号 `.` 相关性极低；且碎石图中有 **2 个显著突出的主成分特征值**！这强有力地证明了模型确实在无监督预测任务中自发学到了拉丁文字符的共现与结构规律。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**“输入 `X = data[t : t+L]`、标签 `y = data[t+1 : t+L+1]` + `CrossEntropyLoss`”** 是所有现代自回归语言模型（从字符级 LSTM 到 GPT 大模型）最底层的统一训练范式（Next-Token Prediction）！

> 💡 **【科研与工程思维】**：
> 1. **Embedding 维度无需等于词表大小**：Mike 课堂中为了极简将 `nn.Embedding(V, V)` 设为方阵，但明确指出列数 `embed_dim` 是独立超参数，大词表场景（如 5 万词）下通常设为 `128~768` 等远小于词表大小的稠密维度。
> 2. **用 PCA/相关矩阵透视“黑盒”**：当原始权重热力图看似杂乱无章时，计算行向量相关矩阵与特征值谱（Scree Plot）能立刻揭示模型是否真正学到了低维语义流形。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **LSTM 元组双双 `.detach()`**：在 `forward` 返回状态时，务必写成 `(h[0].detach(), h[1].detach())`，缺一不可，否则跨步训练会内存暴涨或触发计算图二次反向传播报错。
> 2. **GPU 设备一致性**：模型 `.to(device)` 后，不仅训练数据 `X, y` 要 `.to(device)`，文本生成阶段的单个种子张量也必须 `.to(device)`；而在画图或转 NumPy 前必须先 `.cpu().detach().numpy()`。
> 3. **Colab 切换 GPU 会清空内存**：更改 Runtime Type 为 GPU 会重启内核，必须重新运行前面的数据预处理与模型定义单元格。
> 4. **禁止在 `CrossEntropyLoss` 前加 `Softmax`**：模型最后一层 `nn.Linear(512, vocab_size)` 直接输出原始 logits 即可；仅在推理阶段需要做概率采样时才手动接 `torch.softmax`。
> 5. **多层 LSTM 梯度裁剪与高效清零**：深度循环网络训练推荐在 `loss.backward()` 之后、`optimizer.step()` 之前加入 `nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)` 抑制梯度爆炸，并使用 `optimizer.zero_grad(set_to_none=True)` 减少显存开销；推理生成时配合 `net.eval()` 与 `torch.inference_mode()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: RNN/DUDL_RNN_loremipsum.ipynb
import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 文本预处理：转小写、提取唯一字符表、构建双向查表字典（完整语料详见官方 Notebook）
text = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, "
    "sed do eiusmod tempor incididunt ut labore et dolore magna aliqua."
).lower()
uniquecharacters = sorted(list(set(text)))
letter2number = {ch: i for i, ch in enumerate(uniquecharacters)}
number2letter = {i: ch for ch, i in letter2number.items()}
vocab_size = len(uniquecharacters)

# 将整篇文本转为 1D 整数张量（torch.long 供 nn.Embedding 查表）
data = torch.tensor([letter2number[ch] for ch in text], dtype=torch.long)

# 2. 定义 3 层 LSTM + Embedding 字符级语言模型
class lstmnet(nn.Module):
    def __init__(self, input_size, output_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(input_size, input_size)  # [V, V] 可学习嵌入矩阵
        self.lstm      = nn.LSTM(input_size, hidden_size, num_layers)
        self.out       = nn.Linear(hidden_size, output_size)   # 输出原始 logits

    def forward(self, x, h):
        emb = self.embedding(x)        # [seq_len, 1, embed_dim]
        y, h = self.lstm(emb, h)       # y: [seq_len, 1, 512]
        y = self.out(y)                # y: [seq_len, 1, vocab_size]
        # 关键：将 LSTM 状态元组 (hidden, cell) 均 detach 切断跨步计算图
        return y, (h[0].detach(), h[1].detach())

# 3. 实例化模型并迁移至 GPU
hidden_size, num_layers, seqlength, numepochs = 512, 3, 80, 10
net = lstmnet(vocab_size, vocab_size, hidden_size, num_layers).to(device)
lossfun   = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

# 4. 训练循环：右移 1 字符的 Next-Character Prediction
for epochi in range(numepochs):
    h = None
    for i in range(0, len(data) - seqlength - 1, seqlength):
        X = data[i : i + seqlength].view(seqlength, 1).to(device)        # 输入序列
        y = data[i + 1 : i + seqlength + 1].to(device)                   # 右移 1 位目标

        yHat, h = net(X, h)
        loss = lossfun(yHat.squeeze(1), y)  # [seq_len, vocab_size] vs [seq_len]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)  # 抑制多层 LSTM 梯度爆炸
        optimizer.step()

# 5. 自回归文本生成（从单个种子字符 'q' 贪心解码生成 200 字符）
loremtext = 'q'
x = torch.tensor([[letter2number[loremtext]]], dtype=torch.long).to(device)  # [1, 1]
h = None

net.eval()
with torch.inference_mode():
    for _ in range(200):
        yHat, h = net(x, h)
        # 贪心选取最大 logit 对应的字符索引（若要随机多样性可改为 softmax + multinomial）
        next_idx = torch.argmax(yHat[0, 0]).item()
        loremtext += number2letter[next_idx]
        x = torch.tensor([[next_idx]], dtype=torch.long).to(device)

print("生成的伪拉丁文本:\n", loremtext)

# 6. 提取训练后的 Embedding 矩阵做相关性与 PCA 特征谱分析
E = net.embedding.weight.detach().cpu().numpy()   # [vocab_size, vocab_size]
corr_matrix = np.corrcoef(E)                      # 字符两两嵌入相关性矩阵
eigenvalues = np.linalg.eigvalsh(np.cov(E.T))[::-1]  # PCA 特征值降序（碎石图）
```

#### ✅ 复习速记
- **训练范式**：`X = data[i : i+L]` 预测 `y = data[i+1 : i+L+1]`，配合 `nn.CrossEntropyLoss`（输入为 logits）。
- **解码差异**：`argmax` 贪心解码结果完全确定且对首字符敏感；`Softmax + 概率采样` 可赋予生成文本多样性。
- **表征验证**：对训练后的 `embedding.weight` 计算相关矩阵与 PCA 特征谱，可直观验证模型学到了语言字符共现结构。


---

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 12 章](./12_第12章_迁移学习风格迁移与GANs.md) ｜ [➡️ 下一章：第 14 章](./14_第14章_深度学习伦理与进阶路线.md)

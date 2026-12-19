# 第 2 章：数学基础、NumPy 与 PyTorch 入门

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 1 章](./01_第1章_课程导学与深度学习核心概念.md) ｜ [➡️ 下一章：第 3 章](./03_第3章_梯度下降核心原理与实验.md)

> 📖 **所属课程**：[Mike X Cohen《A Deep Understanding of Deep Learning (with Python intro)》](https://www.udemy.com/course/deeplearning_x/)  
> 📌 **本章范围**：`L011` – `L029`（共 **19 节**） ｜ ⏱️ **累计时长**：3 小时 21 分 28 秒 ｜ 💻 **统计**：13 段 PyTorch/Python 代码 + 9 张架构/张量图示  
> 📂 **对应原课章节**：Section 5: Math, numpy, PyTorch  
> 🎯 **本章主线**：Sec 5：向量矩阵、点积、Softmax、对数、熵与交叉熵、极值、采样与随机种子、导数与 t 检验

---

## 📑 本章课时导航

- [L011. PyTorch or TensorFlow?（PyTorch 还是 TensorFlow？）](#l011) `(00:44)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27951640)
- [L012. Introduction to this section（本章导学：数学、NumPy 与 PyTorch 入门）](#l012) `(02:06)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841902)
- [L013. Spectral theories in mathematics（数学中的谱理论与复杂系统视角）](#l013) `(09:16)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841906)
- [L014. Terms and datatypes in math and computers（数学与计算机中的术语及数据类型）](#l014) `(07:05)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841908)
- [L015. Converting reality to numbers（将现实世界编码为数字）](#l015) `(06:33)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841920)
- [L016. Vector and matrix transpose（向量与矩阵的转置）](#l016) `(06:58)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841922)
- [L017. OMG it's the dot product!（天哪，是点积！）](#l017) `(09:45)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841926)
- [L018. Matrix multiplication（矩阵乘法与维度合法性法则）](#l018) `(15:27)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841934)
- [L019. Softmax（Softmax 函数与概率化直觉）](#l019) `(19:26)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841936)
- [L020. Logarithms（对数函数：为什么深度学习离不开 log？）](#l020) `(08:26)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841938)
- [L021. Entropy and cross-entropy（信息熵与交叉熵）](#l021) `(18:18)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841944)
- [L022. Min/max and argmin/argmax（最值与最值索引）](#l022) `(12:47)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841946)
- [L023. Mean and variance（均值、方差与正则化伏笔）](#l023) `(15:34)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841948)
- [L024. Random sampling and sampling variability（随机抽样与抽样变异性）](#l024) `(11:18)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841952)
- [L025. Reproducible randomness via seeding（随机种子与可复现随机性）](#l025) `(08:37)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841958)
- [L026. The t-test（t 检验：用统计学严谨对比模型优劣）](#l026) `(13:57)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841962)
- [L027. Derivatives: intuition and polynomials（导数直觉、多项式求导与激活函数斜率）](#l027) `(16:39)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841964)
- [L028. Derivatives find minima（用导数寻找极小值与梯度消失预警）](#l028) `(08:32)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841966)
- [L029. Derivatives: product and chain rules（乘法法则与链式法则）](#l029) `(10:00)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841968)

---

<a id="l011"></a>
### L011. PyTorch or TensorFlow?（PyTorch 还是 TensorFlow？）

> 🎬 **课程直达**：[Udemy L011](https://www.udemy.com/course/deeplearning_x/learn/lecture/27951640) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：00:44 ｜ 🏷️ **重要程度**：⭐⭐（背景导读）

#### 📌 核心内容详解

本节为非视频图文阅读课时（Article），位于进入数学基础与代码实战前的过渡位置，核心解答初学者最常纠结的框架选型问题：**为什么本课程选择 PyTorch 而不是 TensorFlow / Keras？**

结合 Mike X Cohen 在整门课程中的教学理念与现代深度学习生态，PyTorch 与 TensorFlow 的核心对比如下：

| 对比维度 | PyTorch（本课程主框架） | TensorFlow / Keras |
| :--- | :--- | :--- |
| **设计哲学** | Pythonic（原生 Python 风格），动态计算图（Eager Execution），调试直观 | 早期以静态计算图为主，TF 2.x 引入 Keras 高层封装 |
| **教学与科研适配** | 代码透明，能清晰看到前向传播、损失计算、反向传播（`loss.backward()`）与梯度更新每一步 | Keras 高度封装（`model.fit()`），容易隐藏底层数学与优化机制 |
| **学术与社区趋势** | 顶会（NeurIPS / ICML / CVPR）与大模型生态的绝对主流 | 工业界传统部署（TF Serving / TFLite）仍有存量 |
| **底层迁移性** | 掌握 PyTorch 与数学原理后，迁移至 JAX / TensorFlow 成本极低 | 仅会调参式 API 则较难理解底层故障 |

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】** ：框架只是工具，真正的护城河是对数学直觉、矩阵维度、梯度流与实验设计的深度理解。Mike 强调选 PyTorch 不仅因为它是学术与工程主流，更因为它能让你“亲手触摸”每一个张量与梯度，避免陷入黑盒调包。

#### 💻 官方 PyTorch / Python 核心代码

本节为纯图文导读课时，无对应官方 Jupyter Notebook 代码。

#### ✅ 复习速记

- **选型共识**：深度学习框架会迭代，但张量运算、自动微分（Autograd）与实验方法论是跨框架通用的核心能力。

---

<a id="l012"></a>
### L012. Introduction to this section（本章导学：数学、NumPy 与 PyTorch 入门）

> 🎬 **课程直达**：[Udemy L012](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841902) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：02:06 ｜ 🏷️ **重要程度**：⭐⭐（章节导读）

#### 📌 核心内容详解

Mike 在本节明确了 Section 5 的定位与高效学习策略：

1. **深度学习的数学并不高深**：深度学习底层绝大多数数学非常直观且基础（主要是基础线性代数、概率统计与导数直觉），只有在后续接触 **Backpropagation（反向传播）** 时才会稍微复杂一些。
2. **按需引入原则**：本章不会一次性塞入所有深度学习数学，而是只讲后续课程必备的 **核心前置基础（Prerequisites）** ，其余进阶数学会在具体模型章节按需讲解。
3. **双轨教学特色（Math + Code）** ：本章每一节都不是枯燥的纯公式推导，而是同步演示如何在 **NumPy** 和 **PyTorch** 中落地实现，并对比两者的 API 异同与数据类型坑点。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】** ：即使你已经具备线性代数与统计学背景，Mike 仍强烈建议**不要直接跳过本章**（可 2 倍速观看），因为真正的收获在于熟悉 NumPy 与 PyTorch 在张量表示、维度轴（`axis` / `dim`）和随机种子机制上的细微差异。

#### 💻 官方 PyTorch / Python 核心代码

本节为章节导学视频，无对应官方 Jupyter Notebook 代码。

#### ✅ 复习速记

- **本章主线**：数学直觉 → NumPy 手动实现 → PyTorch 原生 API 实现 → 对比两者数据类型与行为差异。

---

<a id="l013"></a>
### L013. Spectral theories in mathematics（数学中的谱理论与复杂系统视角）

> 🎬 **课程直达**：[Udemy L013](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841906) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：09:16 ｜ 🏷️ **重要程度**：⭐⭐⭐（数学直觉 / 思维框架）

#### 📌 核心内容详解

本节是一堂高屋建瓴的数学哲学课，Mike 用**谱理论（Spectral Theories）** 以及 **Complicated（繁杂）vs. Complex（复杂）** 两个核心视角，帮我们建立对深度学习本质的顶层认知。

1. **数学中的谱理论（Spectral Theories）**
   - **核心思想**：还原论视角——把一个看起来极其庞杂的对象，分解为大量**极其简单的基本构件**之和（就像白光可以通过棱镜分解为不同频率的彩虹光谱）。
   - **经典案例 1 — Fourier Transform（傅里叶变换）** ：将任意复杂的时序信号或图像，分解为一系列不同频率、相位和幅度的纯正弦波（Sine waves）之和。
   - **经典案例 2 — Eigendecomposition / SVD（特征分解 / 奇异值分解）** ：来自矩阵谱理论，任意矩阵都可分解为一系列简单的秩-1 矩阵（列向量与行向量的外积再乘以标量）之和。
   - **深度学习的谱分解视角**：表面上看深度神经网络密密麻麻，但拆解到单个节点（Unit / Node，Mike 个人不太喜欢称之为“人工神经元”），每个单元做的仅仅是两步小学级运算：
     1. **Dot Product（点积）** ：逐元素相乘再相加；
     2. **Non-linear Activation（非线性激活函数）** ：如简单的 ReLU（只保留正数，负数归零）。

```text
  宏观视角：庞大的深度神经网络 (看似神秘莫测)
        │
        ▼  谱理论 / 还原论拆解
  微观视角：单个计算单元 (Node / Unit)
        │
        ├── Step 1: 线性加权求和 —— Dot Product (wᵀx + b)
        └── Step 2: 非线性变换   —— Activation  (如 ReLU: max(0, z))
```

2. **关键辨析：Complicated（繁杂系统） vs. Complex（复杂系统）**

| 维度 | Complicated（繁杂系统） | Complex（复杂系统） |
| :--- | :--- | :--- |
| **组成部分** | 零件极多，多为线性组件或极少非线性 | 规则/组件不一定多（甚至极少），但包含**大量非线性交互** |
| **可理解性** | **直观、可预测、可理解**（学会原理就能推演行为） | **反直觉、难以预测**（甚至人类无法完全理解其涌现行为） |
| **经典例子** | 汽车发动机、线性代数中的 SVD 算法 | **Conway's Game of Life（康威生命游戏，仅 2 条非线性规则）** 、**Lorenz Attractor（洛伦兹吸引子 / 蝴蝶效应，仅 3 个简单微分方程）** |

3. **深度学习的三重属性：Simple + Complicated + Complex**
   - **Simple（简单）** ：底层数学运算极其简单（点积 + 简单非线性）；
   - **Complicated（繁杂）** ：包含海量参数、层数与连接；
   - **Complex（复杂）** ：大量非线性层层嵌套，导致网络涌现出高度反直觉、难以解释的黑盒行为（可解释性是贯穿本课程的反复思考主题）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：深度学习同时具备 **Simple（单步数学简单）** 、**Complicated（组件数量庞大）** 和 **Complex（非线性叠加导致涌现与不可预测）** 三重特性。

> 💡 **【科研与工程思维】** ：不要被深度网络的“黑盒复杂性”吓倒——既然单个节点的运算完全透明，我们完全可以通过控制变量实验（Controlled Experiments）去系统探索网络的行为规律。

#### 💻 官方 PyTorch / Python 核心代码

本节为数学哲学与概念启蒙课，无对应官方 Jupyter Notebook 代码。

#### ✅ 复习速记

- **一句话区别**：**Complicated** 是“零件多但可推导”（如汽车），**Complex** 是“非线性交互导致涌现与不可预测”（如洛伦兹吸引子、康威生命游戏）。
- **深度学习本质**：由最简单的“点积 + 非线性”反复堆叠而成的既繁杂又复杂的系统。

---

<a id="l014"></a>
### L014. Terms and datatypes in math and computers（数学与计算机中的术语及数据类型）

> 🎬 **课程直达**：[Udemy L014](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841908) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：07:05 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（基础必背）

#### 📌 核心内容详解

本节打通了**线性代数、计算机科学、统计学、NumPy 与 PyTorch** 五大语境下的核心术语与数据类型映射，消除跨学科学习中的概念歧义。

1. **数值集合的维度术语对照表**

| 物理维度 | 线性代数术语 | 几何/直观理解 | 图像示例 | NumPy 术语 | PyTorch 术语 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0D | **Scalar（标量）** | 单个数字（用于缩放向量长度，故名 Scalar） | 单个像素亮度值 | `int` / `float` / 0D array | **`torch.Tensor`** |
| 1D | **Vector（向量）** | 一列（列向量）或一行（行向量）数字 | 展平后的像素序列 | `numpy.ndarray` (array) | **`torch.Tensor`** |
| 2D | **Matrix（矩阵）** | 二维电子表格（行 × 列） | **灰度图（Grayscale）** ：数值越大越亮 | `numpy.ndarray` (2D ndarray) | **`torch.Tensor`** |
| ≥ 3D | **Tensor（张量）** | 数字立方体及更高维数组 | **彩色图（RGB）** ：高 × 宽 × 3 通道 | `numpy.ndarray` (N-D ndarray) | **`torch.Tensor`** |

```text
  灰度图 (2D Matrix)              彩色图 (3D Tensor: R, G, B 三个通道堆叠)
  ┌───────────────┐                  ┌───────────────┐
  │ 0.1  0.4  0.9 │                 ┌┼───────────────┼┐
  │ 0.2  0.8  1.0 │                ┌┼───────────────┼┼┐  ← B 通道
  │ 0.0  0.3  0.7 │                ││               │││  ← G 通道
  └───────────────┘                ││  H × W × 3    ││┘  ← R 通道
  值小=暗，值大=亮                 └┴───────────────┴┘
```

2. **“Data Type（数据类型）”的跨学科歧义消除**
   - **计算机科学语境（本课程唯一采用）** ：指数据在内存中的存储格式，决定可执行的运算类型，如整数（`int`）、浮点数（`float`）、布尔值（`bool`）、字符串（`str`），以及容器类型（Python `list`、`numpy.ndarray`、`torch.Tensor`）。
   - **统计学/社科语境（本课程不采用此称呼）** ：指变量的测量尺度（如分类变量 Categorical、数值变量 Numerical、比率变量 Ratio）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：即使数值内容一模一样（如 `[1, 2, 3]`），Python `list`、`numpy.ndarray` 和 `torch.Tensor` 是完全不同的数据类型！PyTorch 的绝大多数神经网络算子与损失函数**只接受 `torch.Tensor`** ，直接传入 Python `list` 或 `numpy.ndarray` 往往会直接报错（`TypeError` / `AttributeError`）。

> 🔥 **【核心重点】** ：在 PyTorch 中，**万物皆 Tensor**——哪怕是单个标量（0 维）、向量（1 维）、矩阵（2 维）还是高维图像批次（4 维 `[B, C, H, W]`），统一使用 `torch.Tensor` 存储。

#### 💻 官方 PyTorch / Python 核心代码

本节为纯概念幻灯片讲解，无对应官方 Jupyter Notebook 代码（相关代码验证见 `L016` 中的 `type()` 检查）。

#### ✅ 复习速记

- **标量 → 向量 → 矩阵 → 张量**：分别对应 0D、1D、2D 和 ≥3D；灰度图是 2D 矩阵，RGB 彩色图是 3D 张量。
- **排错直觉**：遇到 PyTorch 函数报错，第一步先打印 `type(x)` 和 `x.dtype`、`x.shape`。

---

<a id="l015"></a>
### L015. Converting reality to numbers（将现实世界编码为数字）

> 🎬 **课程直达**：[Udemy L015](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841920) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：06:33 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（数据表示基础）

#### 📌 核心内容详解

深度学习模型只能处理数字，因此建模的第一步是将现实世界的对象与标签转换为数值表示。Mike 将现实世界的数据划分为两大类：

1. **Continuous Reality（连续型现实 / 连续数值）**
   - **特点**：本身具有数值大小意义，取值数量极多甚至无限。
   - **示例**：身高、体重、薪资收入、考试分数、商品评分。
   - **编码方式**：直接用原始数值表示即可（后续通常会做标准化/归一化）。

2. **Categorical Reality（分类型现实 / 离散类别）**
   - **特点**：离散取值，类别数量有限，类别之间没有天然的大小顺序。
   - **示例**：风景图（海洋 vs. 山脉）、动物识别（猫 vs. 狗）、疾病诊断（患病 vs. 健康）。
   - **两种等价的数值编码方法**：
     - **Dummy-coding（虚拟编码 / 哑变量编码）** ：针对**二分类**问题，用 `0`（False/负类）和 `1`（True/正类）表示。例如考试及格=`1`、不及格=`0`，信用卡正常=`0`、欺诈=`1`。数据表示为一个 1D 标签向量 `y = [1, 1, 0]`。
     - **One-hot Encoding（独热编码）** ：本质上就是**多类别的 Dummy-coding 组合**！每个类别占一列，样本属于哪个类别就在对应列填 `1`，其余列全填 `0`，形成一个 2D 矩阵（行=样本，列=类别）。

```text
  示例：电影类型 One-hot Encoding（行 = 样本，列 = 类别）

  样本    真实类型     History   Sci-Fi   Kids
  ─────────────────────────────────────────────
  y1      Sci-Fi    →   [ 0,       1,      0 ]
  y2      Kids      →   [ 0,       0,      1 ]
  y3      History   →   [ 1,       0,      0 ]
```

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】** ：Mike 吐槽深度学习界非常喜欢“给统计学里早就存在的概念起新名字”——**One-hot encoding** 听起来高大上，本质就是统计学里的多列 **Dummy-coding**。看穿术语包装、抓住数学本质是高效学习的关键。

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：为什么多分类不能直接把“历史/科幻/儿童”编码成 `1, 2, 3` 喂给回归模型？因为 `1 < 2 < 3` 会强行引入不存在的**大小与距离顺序**（暗示“儿童”比“历史”大 2 倍）。One-hot 编码保证所有类别彼此正交、距离相等。（注：在 PyTorch `nn.CrossEntropyLoss` 中传入整数类别索引 `0, 1, 2` 时，底层会自动按独热逻辑索引对应类别的 log-softmax 概率，无需手动转 one-hot。）

#### 💻 官方 PyTorch / Python 核心代码

本节为纯概念幻灯片讲解，无对应官方 Jupyter Notebook 代码。

#### ✅ 复习速记

- **连续 vs 分类**：连续变量直接数值化（回归任务）；分类变量用 Dummy-coding（二分类 `0/1`）或 One-hot Encoding（多分类 0/1 矩阵）。

---

<a id="l016"></a>
### L016. Vector and matrix transpose（向量与矩阵的转置）

> 🎬 **课程直达**：[Udemy L016](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841922) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：06:58 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（线性代数必背）

#### 📌 核心内容详解

1. **数学定义与核心性质**
   - **记号**：上标大写 `T`，写作 `vᵀ` 或 `Mᵀ`。
   - **本质**：将**行变为列、列变为行**（第 `i` 行第 `j` 列的元素变为第 `j` 行第 `i` 列）。转置**不改变元素的值与信息内容，只改变排列方向（Orientation）** 。
   - **双重转置还原律**：`(vᵀ)ᵀ = v`，`(Mᵀ)ᵀ = M`。
   - **几何直觉避错**：转置**不是**把矩阵逆时针旋转 90°！旋转 90° 会导致原来的最后一列变成第一行；而转置是沿主对角线翻转，必须保证**第 1 列 → 第 1 行，第 2 列 → 第 2 行**。

```text
  原始矩阵 M (2×4)            转置矩阵 Mᵀ (4×2)
  ┌             ┐             ┌       ┐
  │ 1  2  3  4  │   ──(.T)──▶ │ 1   5 │  ← 原第 1 列变为第 1 行
  │ 5  6  7  8  │             │ 2   6 │  ← 原第 2 列变为第 2 行
  └             ┘             │ 3   7 │
                              │ 4   8 │
                              └       ┘
```

2. **NumPy 与 PyTorch 语法高度一致**
   - 两者都支持简洁属性 `.T`（非原地操作，不改变原变量本身，需赋值保存如 `nvT = nv.T`）。
   - 关键细节：要让 1D 向量能看到“行向量 ↔ 列向量”的转置效果，必须用**双层方括号** `[[1, 2, 3, 4]]` 将其显式定义为 2D 矩阵（shape `(1, 4)`），转置后变为 `(4, 1)`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **1D 数组转置无效坑**：如果你写 `v = np.array([1, 2, 3, 4])`（shape 为 `(4,)`，1D 数组），调用 `v.T` 仍然是 `(4,)`，毫无变化！必须写成二维 `np.array([[1, 2, 3, 4]])`（shape `(1, 4)`），`.T` 才会将其变成 `(4, 1)`。
> 2. **高维张量转置**：在 PyTorch 新版本中，对 3D 及以上张量使用 `.T` 会触发废弃警告，高维张量应使用 `tensor.transpose(dim0, dim1)` 或 `tensor.permute(...)`。
> 3. **非原地操作**：`print(nv.T)` 只是临时返回转置视图，不会永久修改原变量 `nv`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_transpose.ipynb
import numpy as np
import torch

# ==================== 1. NumPy 转置 ====================
# 双层方括号创建 1×4 行向量（2D ndarray）
nv = np.array([[1, 2, 3, 4]])  # shape: (1, 4)
print(nv), print(' ')

# 转置为 4×1 列向量（注意：不会原地修改 nv）
print(nv.T), print(' ')        # shape: (4, 1)

# 双重转置还原为 1×4 行向量
nvT = nv.T
print(nvT.T)                   # shape: (1, 4)

# 2×4 矩阵转置为 4×2
nM = np.array([[1, 2, 3, 4],
               [5, 6, 7, 8]])  # shape: (2, 4)
print(nM), print(' ')
print(nM.T), print(' ')        # shape: (4, 2)
nMT = nM.T
print(nMT.T)                   # shape: (2, 4)

# ==================== 2. PyTorch 转置 ====================
# 语法与 NumPy 几乎一致，仅数据类型为 torch.Tensor
tv = torch.tensor([[1, 2, 3, 4]])  # shape: torch.Size([1, 4])
print(tv), print(' ')
print(tv.T), print(' ')            # shape: torch.Size([4, 1])
tvT = tv.T
print(tvT.T)                       # shape: torch.Size([1, 4])

tM = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])  # shape: torch.Size([2, 4])
print(tM), print(' ')
print(tM.T), print(' ')            # shape: torch.Size([4, 2])
tMT = tM.T
print(tMT.T)                       # shape: torch.Size([2, 4])

# ==================== 3. 检查数据类型差异 ====================
print(f'Variable nv is of type {type(nv)}')  # <class 'numpy.ndarray'>
print(f'Variable nM is of type {type(nM)}')  # <class 'numpy.ndarray'>
print(f'Variable tv is of type {type(tv)}')  # <class 'torch.Tensor'>
print(f'Variable tM is of type {type(tM)}')  # <class 'torch.Tensor'>
```

#### ✅ 复习速记

- **转置口诀**：行变列、列变行，第 1 列变第 1 行；双重转置回原样 `(Mᵀ)ᵀ = M`。
- **代码细节**：一维数组 `[1, 2, 3, 4]` 转置无效，需用 `[[1, 2, 3, 4]]` 显式构造二维行/列向量。

---

<a id="l017"></a>
### L017. OMG it's the dot product!（天哪，是点积！）

> 🎬 **课程直达**：[Udemy L017](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841926) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：09:45 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 深度学习计算基石）

#### 📌 核心内容详解

点积（Dot Product）是整个应用数学与深度学习中最核心的运算之一（单个神经元的加权求和、矩阵乘法、CNN 卷积、风格迁移的 Gram 矩阵全都是它的变体）。

1. **常见数学记号**
   - `a · b`
   - `⟨a, b⟩`（尖括号内积记号）
   - **`aᵀb`** （线性代数与深度学习中**最常见**的记号，原因见 `L018` 矩阵乘法规则）

2. **数学定义与计算步骤**
   - 公式：`aᵀb = Σᵢ₌₁ⁿ aᵢ · bᵢ`（逐元素相乘，然后全部相加）。
   - **输出永远是单个标量（Single Number）** ，无论原向量/矩阵有多大。
   - **前提条件（严苛）** ：两个向量的元素个数（维度）**必须完全相等**；不能通过“补零”强行对齐，因为补零会改变原向量本身。
   - **示例**：`v = [1, 0, 2, 5, -2]`，`w = [2, 8, -6, 1, 0]`，则 `vᵀw = 1×2 + 0×8 + 2×(-6) + 5×1 + (-2)×0 = 2 - 12 + 5 = -5`。

3. **二维矩阵点积（Frobenius 内积，CNN 卷积的核心）**
   - 两个**形状完全相同**的矩阵（如两个 `3×3` 矩阵），同样执行“对应位置元素相乘后全部求和”，输出依然是一个标量。这正是 CNN 中卷积核（Filter Kernel）与图像局部区域滑动做卷积时的核心运算！

4. **点积的物理与统计直觉（极其重要！）**
   - **直觉含义**：点积是用**一个数字衡量两个数学对象之间的“共同性 / 相似度”（Commonality / Similarity）** 。
   - **万物皆点积**：统计学中的**相关系数（Correlation）** 、协方差（Covariance）本质上就是经过归一化处理的点积；深度学习中的**矩阵乘法、卷积（Convolution）、风格迁移的 Gram Matrix** 都是点积的高级应用。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：点积 = 逐元素相乘再求和 = 永远输出单个标量 = 衡量两个同形状对象的相似度。

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **维度严格限制**：`torch.dot(tv1, tv2)` **严格只支持 1D 向量**，如果传入 2D 矩阵会直接报错（而 `np.dot` 对 2D 会退化为矩阵乘法）；并且两向量长度必须严格一致，否则报错 `shapes do not align`。
> 2. **返回值类型差异**：`np.dot(nv1, nv2)` 返回 NumPy 标量整数 `-2`，而 `torch.dot(tv1, tv2)` 返回的是 **0 维 `tensor(-2)`** （单元素张量），如需取出纯 Python 数值应调用 `.item()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_dotproduct.ipynb
import numpy as np
import torch

# ==================== 1. NumPy 点积 ====================
nv1 = np.array([1, 2, 3, 4])    # shape: (4,)
nv2 = np.array([0, 1, 0, -1])   # shape: (4,)

# 方法一：调用内置函数 np.dot（推荐）
print(np.dot(nv1, nv2))         # 输出: -2 (1*0 + 2*1 + 3*0 + 4*(-1) = -2)

# 方法二：按定义手动逐元素相乘再求和
print(np.sum(nv1 * nv2))        # 输出: -2

# ==================== 2. PyTorch 点积 ====================
tv1 = torch.tensor([1, 2, 3, 4])   # shape: torch.Size([4])
tv2 = torch.tensor([0, 1, 0, -1])  # shape: torch.Size([4])

# 方法一：torch.dot（仅支持 1D 向量）
print(torch.dot(tv1, tv2))         # 输出: tensor(-2) —— 注意仍是 Tensor 类型！

# 方法二：按定义手动计算
print(torch.sum(tv1 * tv2))        # 输出: tensor(-2)
```

#### ✅ 复习速记

- **三要素**：同长度/同形状、逐元素乘加、输出单标量。
- **核心直觉**：点积度量两个对象的相似度；CNN 卷积的每一步本质就是图像块与卷积核的 2D 点积。

---

<a id="l018"></a>
### L018. Matrix multiplication（矩阵乘法与维度合法性法则）

> 🎬 **课程直达**：[Udemy L018](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841934) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：15:27 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试）

#### 📌 核心内容详解

Mike 强调：**矩阵乘法本质上只是按特定顺序排列的一系列点积**，而在深度学习工程实战中，**比手算乘法更重要的是瞬间判断矩阵乘法是否合法、以及输出矩阵的维度（Shape）** ！

1. **矩阵尺寸记忆法**：**M × N** = **M** rows（行）× **N** columns（列）—— Mike 的趣味口诀：**"Mr. Nice guy"**（**M**-rows, **N**-columns）。
2. **矩阵乘法合法性黄金法则（内维相等，外维定形）**

```text
   矩阵 A (M × N)   @   矩阵 B (N × K)   =   结果矩阵 C (M × K)
          │   ▲             ▲   │
          │   └─ 内维必须相等 ─┘   │
          └────── 外维决定输出尺寸 ──────┘
```

- **不满足交换律**：若 `A` 是 `5×2`，`B` 是 `2×7`，则 `A @ B` 合法且输出 `5×7`；但 `B @ A`（`2×7` 与 `5×2`）**完全不合法**！
- **转置拯救维度**：若 `C` 是 `3×7`，`A` 是 `3×4`，`C @ A` 不合法，但 `Cᵀ` 是 `7×3`，因此 `Cᵀ @ A` 合法且输出 `7×4`。
- **揭秘点积记号 `vᵀw`** ：线性代数默认向量是列向量（`5×1`），`v @ w`（`5×1` 与 `5×1`）不合法；将 `v` 转置为行向量（`1×5`）后，`vᵀ @ w` 的尺寸为 `(1×5) @ (5×1) → (1×1)`，刚好得到单个标量！

3. **矩阵乘法的计算机制**
   - 结果矩阵第 `i` 行第 `j` 列的元素 `C[i, j]` = **左矩阵第 `i` 行**与**右矩阵第 `j` 列**的点积。

4. **Python 中的矩阵乘法与跨库互操作实验**
   - Python 使用 `@` 运算符作为 `np.matmul(A, B)` / `torch.matmul(A, B)` 的简写。
   - **Mike 的实验**：在 PyTorch 中测试 `torch.Tensor` (`A`) 直接 `@` `np.ndarray` (`C1`)。在 `dtype` 兼容时 PyTorch 与 NumPy 有时能友好互操作，但在后续真实神经网络训练中（尤其涉及 `float32` vs `float64` 精度或 GPU 设备时），显式转换为 `torch.tensor(C1, dtype=torch.float)` 才是安全规范的做法。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：神经网络每一层全连接层 `nn.Linear(in_features, out_features)` 的前向传播本质都是 `[Batch, in_features] @ [in_features, out_features] → [Batch, out_features]`。牢记“**内维对齐，外维输出**”就能秒杀 90% 的张量维度报错！

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **`*` 与 `@` 切勿混淆**：在 NumPy 和 PyTorch 中，`A * B` 是**逐元素乘法（Hadamard Product）** ，只有 `A @ B`（或 `torch.matmul`）才是**矩阵乘法**！
> 2. **`float64` vs `float32` 与跨库类型坑**：`np.random.randn()` 默认生成 `float64`，而 `torch.randn()` 默认生成 `float32`。在 PyTorch 2.x 中，直接 `Tensor @ ndarray` 会报 `TypeError`；即便先用 `torch.tensor(C1)` 转换（仍保留 `float64`），与 `float32` 张量相乘也会报 `RuntimeError: expected m1 and m2 to have the same dtype, but got: float != double`。务必显式指定 `dtype=torch.float`（即 `torch.float32`）。
> 3. **【PyTorch 2.x / 现代规范提示】** ：下方课堂代码用 `np.round(A @ C2, 2)` 对 CPU 无梯度张量四舍五入，但在 GPU 张量或开启自动微分（`requires_grad=True`）时会报错；现代 PyTorch 规范应使用原生 `torch.round(A @ C2, decimals=2)`，或先转为 `(A @ C2).detach().cpu().numpy()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_matrixMult.ipynb
import numpy as np
import torch

# ==================== 1. NumPy 矩阵乘法 ====================
A = np.random.randn(3, 4)  # shape: (3, 4)
B = np.random.randn(4, 5)  # shape: (4, 5)
C = np.random.randn(3, 7)  # shape: (3, 7)

# 合法：(3, 4) @ (4, 5) -> (3, 5)
print(np.round(A @ B, 2)), print(' ')
# 不合法（内维不匹配，取消注释会报 ValueError）：
# print(np.round(A @ C, 2))   # (3, 4) vs (3, 7)
# print(np.round(B @ C, 2))   # (4, 5) vs (3, 7)

# 转置后合法：(7, 3) @ (3, 4) -> (7, 4)
print(np.round(C.T @ A, 2))

# ==================== 2. PyTorch 矩阵乘法 ====================
# 注意：PyTorch 直接用 torch.randn，无需 .random 子模块
A  = torch.randn(3, 4)                        # float32, shape: [3, 4]
B  = torch.randn(4, 5)                        # float32, shape: [4, 5]
C1 = np.random.randn(4, 7)                    # float64 ndarray, shape: (4, 7)
C2 = torch.tensor(C1, dtype=torch.float)      # 显式转为 float32 Tensor, shape: [4, 7]

# print(np.round(A @ B, 2))     # 合法 -> [3, 5]
# print(np.round(A @ B.T, 2))   # 不合法 -> [3, 4] vs [5, 4]
print(np.round(A @ C2, 2))      # 推荐：统一为同 dtype 的 Tensor 后再相乘 -> [3, 7]
```

#### ✅ 复习速记

- **维度口诀**：`M×N`（Mr. Nice guy = 行×列）；`(M×N) @ (N×K) = (M×K)`（内维相等，外维定形）。
- **运算符**：`@` 是矩阵乘，`*` 是逐元素乘；PyTorch 权重与数据统一用 `torch.float`（`float32`）。

---

<a id="l019"></a>
### L019. Softmax（Softmax 函数与概率化直觉）

> 🎬 **课程直达**：[Udemy L019](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841936) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：19:26 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 多分类基石 / 高频面试）

#### 📌 核心内容详解

Softmax 是多分类神经网络输出层的标准概率化工具（Mike 戏称它为 **"Softmaxerizer 机器"**），负责将模型输出的任意原始实数分数（Logits）转换为可解释的概率分布。

1. **前置基础：自然指数 `eˣ`**
   - 自然常数 `e ≈ 2.71828...`（无理数，`eˣ` 的导数仍是 `eˣ`）。
   - **关键特性**：`eˣ` **严格为正（`eˣ > 0`）** ，即使 `x` 是很大的负数也不会小于等于 0；同时正半轴增长极快。这天然满足了“概率必须非负”的要求。

2. **Softmax 数学公式与数值示例**
   - 对一组实数 `z = {z₁, z₂, ..., zₙ}`，第 `i` 个元素的 Softmax 变换为：
     `σ(zᵢ) = e^(zᵢ) / Σⱼ₌₁ⁿ e^(zⱼ)`
   - **手算案例 1**：`z = [1, 2, 3]` → `eᶻ ≈ [2.72, 7.39, 20.09]`，总和 `≈ 30.20` → `σ = [0.09, 0.24, 0.67]`，总和严格等于 `1`。
   - **手算案例 2（含负数）** ：`z = [1, -2, 3]` → `eᶻ ≈ [2.72, 0.14, 20.09]`，总和 `≈ 22.94` → `-2` 对应的概率骤降至 `0.006`，`1` 对应 `0.118`（约 `0.12`），而最大值 `3` 的概率跃升至 `0.876`（约 `0.88`）。

```text
  神经网络原始输出 (Logits, 任意实数)          Softmaxerizer              类别概率分布 (均 ∈ (0,1), 和 = 1)
  ┌─────────────────────────┐             ┌────────────────┐           ┌────────────────────────┐
  │  猫 (cat)     :  3.0    │ ──────────▶ │                │ ────────▶ │  P(猫)   = 0.876       │
  │  狗 (dog)     :  1.0    │ ──────────▶ │  e^(zᵢ) / Σeᶻ  │ ────────▶ │  P(狗)   = 0.118       │
  │  汽车 (car)   : -2.0    │ ──────────▶ │                │ ────────▶ │  P(汽车) = 0.006       │
  └─────────────────────────┘             └────────────────┘           └────────────────────────┘
```

3. **Mike 的深度直觉与可视化洞察**
   - **强非线性放大效应（赢家通吃倾向）** ：由于指数函数增长极快，较大数值会被剧烈放大，较小/负数被压缩到接近 0。
   - **类别数越多，单类概率均值越低**：在同样范围 `[-2, +2]` 内，若只有 5 个数，最大值 Softmax 可达 `0.6`；若有 50 个数，最大值可能只有 `0.1`，因为所有输出必须分摊总和 `1`。
   - **对数空间下的线性性**：将 y 轴设为 `log` 尺度（`plt.yscale('log')`）后，`z` 与 `log(σ(z))` 呈现**完美的直线关系**——Softmax 本质上是在对数空间中的线性平移变换！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🎯 **【高频面试】** ：Softmax 的数值稳定性技巧是什么？直接计算 `e^(zᵢ)` 当 `zᵢ` 很大时极易上溢（Overflow, `inf/inf = NaN`）。工程上会先减去最大值：`σ(zᵢ) = e^(zᵢ - max(z)) / Σⱼ e^(zⱼ - max(z))`，数学完全等价且绝对不会上溢。

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **实例化与数据类型**：`nn.Softmax(dim=0)` 是一个**类（Class）** ，需要先实例化 `softfun = nn.Softmax(dim=0)`，且输入必须是 `torch.Tensor`（直接传 Python `list` 或 `np.ndarray` 会报错）。
> 2. **多分类训练别画蛇添足**：在 PyTorch 中使用 `nn.CrossEntropyLoss()` 时，**模型最后一层不要加 `nn.Softmax`** ！因为 `CrossEntropyLoss` 内部已经融合了数值更稳定的 `LogSoftmax + NLLLoss`，直接传原始 Logits 即可。
> 3. **【PyTorch 2.x / 现代规范提示】** ：课堂代码使用 `torch.Tensor(z)` 构造张量，在现代 PyTorch 中更推荐使用小写工厂函数 `torch.tensor(z, dtype=torch.float32)`（避免旧式 `torch.Tensor(5)` 误创建长度为 5 的未初始化张量）；此外，将带梯度或 GPU 上的张量传入 `np.corrcoef` 等 NumPy 函数前，必须先调用 `sigmaT.detach().cpu().numpy()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_softmax.ipynb
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ==================== 1. NumPy 手动实现 Softmax ====================
z = [1, 2, 3]
num = np.exp(z)            # 分子: e^z
den = np.sum(np.exp(z))    # 分母: Σ e^z
sigma = num / den

print(sigma)               # [0.09003057 0.24472847 0.66524096]
print(np.sum(sigma))       # 1.0

# 25 个随机整数可视化（观察对数坐标下的线性关系）
z = np.random.randint(-5, high=15, size=25)
num = np.exp(z)
den = np.sum(num)
sigma = num / den

plt.plot(z, sigma, 'ko')
plt.xlabel('Original number (z)')
plt.ylabel('Softmaxified $\sigma$')
plt.yscale('log')          # 对数坐标下呈完美直线！
plt.title('$\sum\sigma$ = %g' % np.sum(sigma))
plt.show()

# ==================== 2. PyTorch nn.Softmax 实现 ====================
# 第一步：实例化 Softmax 类，指定沿第 0 维计算
softfun = nn.Softmax(dim=0)

# 第二步：必须先转为 torch.Tensor 再传入
sigmaT = softfun(torch.Tensor(z))  # shape: torch.Size([25])
print(sigmaT)

# 验证手动实现与 PyTorch 实现完全一致（相关系数 r = 1.0）
plt.plot(sigma, sigmaT, 'ko')
plt.xlabel('"Manual" softmax')
plt.ylabel('Pytorch nn.Softmax')
plt.title(f'The two methods correlate at r={np.corrcoef(sigma, sigmaT)[0, 1]}')
plt.show()
```

#### ✅ 复习速记

- **公式与性质**：`σ(zᵢ) = e^(zᵢ) / Σⱼ e^(zⱼ)`，输出全在 `(0, 1)` 且总和严格为 `1`。
- **关键洞见**：指数效应拉大高分与低分差距；在 `log` 坐标下 Softmax 是线性变换。

---

<a id="l020"></a>
### L020. Logarithms（对数函数：为什么深度学习离不开 log？）

> 🎬 **课程直达**：[Udemy L020](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841938) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：08:26 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（数学直觉 / 优化核心）

#### 📌 核心内容详解

对数函数（Logarithm）是机器学习与深度学习优化中无处不在的“数值显微镜”，本节彻底讲清**为什么优化目标几乎都要套一层 `log`** 。

1. **互为反函数关系**：自然对数 `ln(x)`（底数为 `e`，代码中写为 `np.log(x)` / `torch.log(x)`）与自然指数 `eˣ` 互为反函数：
   - `ln(eˣ) = x` 且 `e^(ln x) = x`（图像上与 `y = x` 恒等线完全重合）。
   - 定义域严格要求 **`x > 0`** （`log(0)` 为 `-∞`，负数无实数定义）。

2. **深度学习热爱 `log` 的两大核心原因**
   - **原因 1 — 严格单调递增（Monotonicity）** ：`x` 增大则 `log(x)` 必增大，`x` 减小则 `log(x)` 必减小（对比非单调的 `sin(x)`）。因此，**最小化/最大化 `x` 与最小化/最大化 `log(x)` 的最优解完全相同！**
   - **原因 2 — 拉伸接近 0 的极小数值（数值精度救星）** ：在 `(0, 1]` 区间内，等间距的 `x` 经过 `log` 映射后，越靠近 `0` 的点在 y 轴上被拉得越开！深度学习中经常要优化极小的概率值或损失值，直接操作极小浮点数极易产生下溢与精度丢失，取 `log` 后数值间距被大幅拉开，计算机优化起来轻松得多。

3. **不同底数（`ln` / `log₂` / `log₁₀`）的差异**
   - 所有对数都满足单调性、正定义域和拉伸小值特性，区别仅在于常数倍的斜率缩放。
   - 深度学习默认采用**自然对数 `ln`（`np.log`）** ，因为它与 `eˣ`（Sigmoid、Softmax）搭配求导最简洁。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：使用 `log` 优化概率的两大法宝：**① 严格单调不改变极值点位置**；**② 拉伸 `(0, 1)` 区间内接近 0 的极小数，避免浮点数精度灾难**（顺带还能把连乘概率变成连加，防止下溢）。

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：`np.log(0)` 或 `torch.log(0)` 会产生 `-inf` 进而导致梯度 `NaN`！手写对数损失时常需加极小平滑项 `eps = 1e-8`（如 `torch.log(p + 1e-8)`），或直接使用 PyTorch 内置的数值稳定版本（如 `F.log_softmax`、`nn.CrossEntropyLoss`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_log.ipynb
import numpy as np
import matplotlib.pyplot as plt

# ==================== 1. 绘制 log(x) 观察拉伸小值效应 ====================
# 注意：起点设为 0.0001 而非 0，避免 log(0) = -inf
x = np.linspace(.0001, 1, 200)
logx = np.log(x)

fig = plt.figure(figsize=(10, 4))
plt.rcParams.update({'font.size': 15})
plt.plot(x, logx, 'ks-', markerfacecolor='w')
plt.xlabel('x')
plt.ylabel('log(x)')
plt.show()

# ==================== 2. 验证 log 与 exp 互为反函数 ====================
x = np.linspace(.0001, 1, 20)
logx = np.log(x)
expx = np.exp(x)

plt.plot(x, x, color=[.8, .8, .8])         # 参考恒等线 y = x
plt.plot(x, np.exp(logx), 'o', markersize=8)
plt.plot(x, np.log(expx), 'x', markersize=8)
plt.xlabel('x')
plt.ylabel('f(g(x))')
plt.legend(['unity', 'exp(log(x))', 'log(exp(x))'])
plt.show()
```

#### ✅ 复习速记

- **单调保极值**：优化 `log(f(x))` 等价于优化 `f(x)`。
- **拉伸极小数**：越接近 0，`log(x)` 间距越大，极大提升极小概率的数值计算稳定性。

---

<a id="l021"></a>
### L021. Entropy and cross-entropy（信息熵与交叉熵）

> 🎬 **课程直达**：[Udemy L021](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841944) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：18:18 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 分类损失函数基石 / 高频面试）

#### 📌 核心内容详解

本节是整个分类深度学习的灵魂基础——从香农信息熵出发，平滑推导出深度学习最核心的损失函数：**Cross-Entropy（交叉熵）** 与 **Binary Cross-Entropy（二元交叉熵, BCE）** 。

1. **Shannon Entropy（香农信息熵）**
   - **区分物理学熵**：深度学习用的是 Claude Shannon 的**信息论熵**（而非热力学第二定律的熵），用于衡量一个随机变量的**不确定性（Uncertainty）或平均惊讶度（Surprise）** 。
   - **直觉规律**：当事件概率 `p = 0.5`（完全随机、最难预测）时，熵达到**最大值**；当 `p → 0`（几乎不发生）或 `p → 1`（必然发生）时，系统高度确定，熵趋近于 **0**。
   - **数学公式**：
     `H(X) = -Σᵢ p(xᵢ) · log(p(xᵢ))`
     - 为什么前面有个负号？因为 `p ∈ [0, 1]`，所以 `log(p) ≤ 0`，加负号是为了让熵为**非负数（`≥ 0`，并约定 `0 · log(0) = 0`）** 便于解释。
     - 单位：用 `log₂` 时单位为 **bits（比特）** ；用自然对数 `ln` 时单位为 **nats（奈特）** ，概念完全一致。**PyTorch 中的 `nn.CrossEntropyLoss` 与 `F.binary_cross_entropy` 默认均采用自然对数 `ln`** 。
   - **熵 vs. 方差**：两者都度量变异性，但**熵是非线性的、不对数据分布做正态假设**；方差更适合近似正态分布的数据。
   - **二元事件的完整展开（防漏项！）** ：若事件发生概率为 `p`，则**不发生的概率为 `1 - p`** ，必须两项求和：
     `H = -[ p · log(p) + (1 - p) · log(1 - p) ]`

2. **Cross-Entropy（交叉熵）与深度学习分类损失**
   - **定义**：衡量**两个概率分布**（真实分布 `p` 与模型预测分布 `q`）之间的差异：
     `H(p, q) = -Σᵢ pᵢ · log(qᵢ)`
   - **在深度学习中的角色**：
     - `p` = 真实标签分布（Ground Truth，如猫图 `p = [1, 0]`）；
     - `q` = 模型经 Softmax/Sigmoid 输出的预测概率（如训练前 `q = [0.5, 0.5]`，训练后 `q = [0.99, 0.01]`）。
   - **二元交叉熵（BCE）的化简直觉**：当真实标签是确定性的 `p = [1, 0]` 时，`p₁ = 0` 使第二项直接消失，公式化简为 `H = -log(q₀)`——预测概率 `q₀` 越接近 `1`，`-log(q₀)` 越接近 `0`（损失越小）；预测越离谱（`q₀ → 0`），损失飙升至 `+∞`！
   - **非对称性（不可交换！）** ：`H(p, q) ≠ H(q, p)`！若颠倒 `p` 和 `q`，不仅数值完全不同，当 `p` 中含 `0` 时计算 `log(p)` 还会直接触发 `log(0)` 除零/无穷大警告。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：**本节超级高频踩坑点——`F.binary_cross_entropy(input, target)` 参数顺序！**
> - 数学公式写的是 `H(p, q) = -Σ p · log(q)`（真实 `p` 在前，预测 `q` 在后）；
> - 但 **PyTorch 的 `F.binary_cross_entropy(q_tensor, p_tensor)` 要求：第 1 个参数是模型预测概率 `q`（`input`），第 2 个参数才是真实标签 `p`（`target`）** ！
> - Mike 在视频中现场踩坑演示：把 `(p_tensor, q_tensor)` 传反后，本该是 `1.3863` 的结果暴涨成了 `75.0`（因为 PyTorch 内部会将 `log(0)` 截断为 `-100`，`-[0.25×0 + 0.75×(-100)] = 75.0`）！另外，输入必须是 `torch.Tensor` 而非 Python `list`。
> - **【PyTorch 2.x / 现代规范提示】** ：实际训练二分类模型时，强烈推荐使用 **`nn.BCEWithLogitsLoss()`**（直接输入未经过 Sigmoid 的原始 Logits），而非手动 `Sigmoid + F.binary_cross_entropy` / `nn.BCELoss`；前者内部融合了 Log-Sum-Exp 技巧，数值稳定性远高于后者，可有效避免 `log(0)` 导致的梯度爆炸或 `NaN`。

> 🎯 **【高频面试】** ：为什么二分类/多分类任务用 Cross-Entropy 而不用 MSE（均方误差）？因为 Cross-Entropy 配合 Softmax/Sigmoid 求导后梯度形式简洁（`ŷ - y`），在预测严重错误时梯度大、收敛快；而 MSE 配合 Sigmoid 容易出现梯度饱和（梯度趋近于 0，学不动）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_entropy.ipynb
import numpy as np
import torch
import torch.nn.functional as F

# ==================== 1. 信息熵：常见错误 vs 正确写法 ====================
p = 0.25
# 错误！漏掉了“事件不发生（1 - p = 0.75）”这一项
H_wrong = -(p * np.log(p))
print('Wrong entropy: ' + str(H_wrong))

# 正确写法 1：对所有互斥事件求和（概率和必须为 1）
x = [0.25, 0.75]
H = 0
for prob in x:
    H -= prob * np.log(prob)
print('Correct entropy: ' + str(H))  # 0.5623...

# 正确写法 2：N=2 二元事件显式展开
H_bin = -(p * np.log(p) + (1 - p) * np.log(1 - p))
print('Correct entropy: ' + str(H_bin))

# ==================== 2. 交叉熵：NumPy 手动计算 ====================
# 注意：p 和 q 各自内部所有概率之和必须为 1
p = [1, 0]          # 真实标签分布（如：确实是猫）
q = [0.25, 0.75]    # 模型预测概率分布

H_ce = 0
for i in range(len(p)):
    H_ce -= p[i] * np.log(q[i])
print('Cross entropy: ' + str(H_ce))        # 1.38629...

# 显式展开 & 当 p=[1,0] 时的代数化简
H_manual = -(p[0] * np.log(q[0]) + p[1] * np.log(q[1]))
H_simple = -np.log(q[0])
print('Manually simplified: ' + str(H_simple))  # 同样为 1.38629...

# ==================== 3. PyTorch F.binary_cross_entropy ====================
# 必须先转为 torch.Tensor（直接传 list 会报错）
q_tensor = torch.Tensor(q)   # 预测概率 (input)
p_tensor = torch.Tensor(p)   # 真实标签 (target)

# ⚠️ 注意参数顺序：预测 q 在前，真实 p 在后！（官方 notebook 源码故意留坑演示）
# F.binary_cross_entropy(p_tensor, q_tensor)  # 传反会输出错误值 ~75.0！
bce_loss = F.binary_cross_entropy(q_tensor, p_tensor)
print('PyTorch BCE:', bce_loss)  # tensor(1.3863) —— PyTorch 对每个元素独立算 BCE 再求平均：元素0为 -ln(0.25)=1.3863，元素1为 -ln(1-0.75)=1.3863，均值仍为 1.3863（实战二分类只需传单个正类概率 q[0] 与标签 p[0]）
```

#### ✅ 复习速记

- **熵 vs 交叉熵**：熵 `H(p) = -Σ p log p` 度量单个分布的不确定性（`p=0.5` 最大）；交叉熵 `H(p, q) = -Σ p log q` 度量真实分布 `p` 与预测分布 `q` 的差异。
- **核心防坑**：交叉熵不对称；PyTorch `F.binary_cross_entropy(pred, target)` 永远是**预测值在前、真实标签在后**。

---

<a id="l022"></a>
### L022. Min/max and argmin/argmax（最值与最值索引）

> 🎬 **课程直达**：[Udemy L022](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841946) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：12:47 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 分类推理必备）

#### 📌 核心内容详解

1. **`min / max` vs. `argmin / argmax` 的本质区别**
   - **`min / max`** ：返回集合中最小/最大的**数值本身（Value）** 。
   - **`argmin / argmax`** ：`arg` = argument，返回最小/最大值所在的**位置索引（Location / Index）** 。
   - **1-based vs 0-based 计数差异**：人类语言和数学中通常从 `1` 开始数；Python / NumPy / PyTorch 一律从 `0` 开始索引（0-based）。

2. **为什么深度学习离不开 `argmax`？**
   - 分类模型经过 Softmax 输出的是一个**概率向量**（例如 `[0.0, 0.1, 0.8, 0.1]`，对应 `[松鼠, 汽车, 停车标志, 行人]`）。
   - 我们真正想知道的是“**模型认为它属于哪一类**”，因此对输出向量调用 **`argmax`** ，得到最高概率对应的索引 `2`，再查类别表即可得出预测结果“停车标志”。

3. **矩阵按轴（`axis` / `dim`）求最值（极易混淆！）**
   - 不传 `axis`：对整个矩阵展平求全局最值/线性索引。
   - **`axis=0`（跨行压缩 → 每列一个结果）** ：沿着行方向向下比较，找出**每一列**的最小值。
   - **`axis=1`（跨列压缩 → 每行一个结果）** ：沿着列方向向右比较，找出**每一行**的最小值。

```text
  矩阵 M (2×3):
          col0  col1  col2
  row0:  [  0,    1,   10 ]  ──(axis=1, 按行求min)──▶ min = [0, 5],  argmin = [0, 2]
  row1:  [ 20,    8,    5 ]
            │     │     │
            ▼     ▼     ▼
  (axis=0, 按列求min): min = [0, 1, 5], argmin = [0, 0, 1]
```

4. **NumPy 与 PyTorch 的重大 API 行为差异**
   - 在 1D 向量上，两者几乎完全一致（`torch.min(v)`、`torch.argmin(v)`）。
   - 在 2D 矩阵传入 `axis`（或 `dim`）时： **`np.min(M, axis=0)` 只返回最小值数组**；而 **`torch.min(M, axis=0)` 返回一个命名元组（`torch.return_types.min`）** ，同时包含 `.values`（最小值张量）和 `.indices`（对应索引张量，即 `argmin`）两个属性！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **切勿直接把 `torch.max(logits, dim=1)` 当张量用**！它返回的是 `(values, indices)` 命名元组，分类推理取预测类别必须写 `preds = torch.max(logits, dim=1).indices` 或更简洁的 `preds = torch.argmax(logits, dim=1)`。
> 2. **记忆 `axis=0` vs `axis=1` 的无痛窍门**：不确定时，像 Mike 那样立刻建一个 `2×3` 的小矩阵打印验证——结果有 3 个数就是每列一个（`axis=0`），有 2 个数就是每行一个（`axis=1`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_argmin.ipynb
import numpy as np
import torch

# ==================== 1. NumPy: 1D 向量与 2D 矩阵 ====================
v = np.array([1, 40, 2, -3])
minval, maxval = np.min(v), np.max(v)       # -3, 40
minidx, maxidx = np.argmin(v), np.argmax(v) # 3, 1 (0-based 索引)
print(f'Min val is {v[minidx]}, max val is {v[maxidx]}')

M = np.array([[0, 1, 10],
              [20, 8, 5]])  # shape: (2, 3)

minvals1 = np.min(M)          # 整个矩阵最小值: 0
minvals2 = np.min(M, axis=0)  # 每列最小值 (跨行): [0, 1, 5]
minvals3 = np.min(M, axis=1)  # 每行最小值 (跨列): [0, 5]

minidx1 = np.argmin(M)          # 全局线性索引: 0
minidx2 = np.argmin(M, axis=0)  # 每列最小值所在行号: [0, 0, 1]
minidx3 = np.argmin(M, axis=1)  # 每行最小值所在列号: [0, 2]

# ==================== 2. PyTorch: 重点对比带 axis 的返回对象 ====================
v_t = torch.tensor([1, 40, 2, -3])
print('Min,max: %g,%g' % (torch.min(v_t), torch.max(v_t)))
print('Min,max indices: %g,%g' % (torch.argmin(v_t), torch.argmax(v_t)))

M_t = torch.tensor([[0, 1, 10],
                    [20, 8, 5]])  # shape: [2, 3]

min1 = torch.min(M_t)          # 无 axis: 返回单元素 tensor(0)
min2 = torch.min(M_t, axis=0)  # 带 axis: 返回命名元组 (values, indices)！
min3 = torch.min(M_t, axis=1)

print(min1)
print(min2.values)             # tensor([0, 1, 5])
print(min2.indices)            # tensor([0, 0, 1]) —— 自动附带 argmin！
```

#### ✅ 复习速记

- **`max` 取值，`argmax` 取位置**：多分类推理用 `torch.argmax(outputs, dim=1)` 从概率/Logits 向量中提取预测类别索引。
- **PyTorch 特色**：带 `dim/axis` 参数的 `torch.min()` / `torch.max()` 返回包含 `.values` 和 `.indices` 的复合对象。

---

<a id="l023"></a>
### L023. Mean and variance（均值、方差与正则化伏笔）

> 🎬 **课程直达**：[Udemy L023](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841948) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：15:34 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（统计基础 / 归一化与正则化前置）

#### 📌 核心内容详解

均值与方差不仅是统计学基石，更是深度学习中 **数据归一化（Normalization / BatchNorm）** 、**权重初始化**以及 **L1 / L2 正则化** 的数学源头。

1. **Mean（均值 / 算术平均）**
   - 公式：`x̄ = (1 / n) · Σᵢ₌₁ⁿ xᵢ`（也记作 `μ`）。
   - **适用前提与失效场景**：均值适合近似正态（高斯）分布；对于**双峰分布（Bimodal）** 或**强偏态分布（如居民收入/财富分布）** ，均值会落在数据稀疏处或被极端大值拉偏，不能很好地代表集中趋势（此时中位数更合适，但深度学习中仍以均值为绝对主流）。

2. **Variance（方差）、Standard Deviation（标准差）与 MAD（平均绝对偏差）**
   - **样本方差（无偏方差）公式**：`σ² = [1 / (n - 1)] · Σᵢ₌₁ⁿ (xᵢ - x̄)²`
   - **标准差**：方差的算术平方根 `σ = √(σ²) = (σ²)^(1/2)`，与原数据量纲一致。
   - **Mike 三连问拆解公式直觉**：
     1. *为什么要先减均值（Mean-centering）？* —— 为了衡量围绕中心的离散度，使数据整体平移（如每个数加 100）后方差保持不变。
     2. *为什么要平方？* —— 若不平方，正负偏差之和恒等于 `0`（`Σ(xᵢ - x̄) ≡ 0`）；平方不仅消除负号，还处处可导、利于微积分优化，并放大了大误差的惩罚。
     3. *为什么不用绝对值？* —— 用绝对值就得到了 **MAD（Mean Absolute Difference）** ：`(1/n) · Σ|xᵢ - x̄|`。MAD 对离群点（Outliers）更鲁棒；而**平方 vs 绝对值**的差异，正是后续深度学习中 **L2 正则化（权重平方和）vs L1 正则化（权重绝对值和）** 的核心区别！

3. **有偏方差（`ddof=0`，除以 `n`） vs. 无偏方差（`ddof=1`，除以 `n - 1`）**
   - **自由度直觉**：因为公式里已经使用了样本均值 `x̄`，而所有 `(xᵢ - x̄)` 之和必为 0，这意味着损失了 1 个自由度（Degrees of Freedom），除以 `n - 1` 才能得到无偏估计。
   - **Mike 的大数对比实验**：
     - 小样本（`n = 7`）：`ddof=0` 与 `ddof=1` 差异显著；
     - 大样本（`N = 10000`）：两者几乎完全一致（差异微乎其微）。深度学习通常处理海量样本，因此即使忘写 `ddof=1` 影响也极小，但在小样本统计分析中务必严谨。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：**NumPy 与 PyTorch 的默认方差自由度修正正好相反！**
> - `np.var(x)` 默认 **`ddof=0`** （有偏方差，除以 `n`），需显式写 `np.var(x, ddof=1)` 才为无偏方差；
> - `torch.var(x)` 默认 **`correction=1`** （无偏方差，除以 `n - 1`；注：PyTorch 2.x 已废弃旧参数 `unbiased=True`，统一改用 `correction=1` / `correction=0`，且 PyTorch 中没有 `ddof` 参数名）！跨库对齐小批量数值（如手写 BatchNorm 验证）时，务必检查这一默认参数差异！

> 🔥 **【核心重点】** ：记住平方偏差（方差 → 欧氏距离 → **L2 正则化**）与绝对偏差（MAD → **L1 正则化**）的深层对应关系。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_meanvar.ipynb
import numpy as np

# ==================== 1. 均值计算 ====================
x = [1, 2, 4, 6, 5, 4, 0]
n = len(x)

mean1 = np.mean(x)
mean2 = np.sum(x) / n
print(mean1, mean2)  # 均为 3.142857...

# ==================== 2. 方差：揭示 NumPy ddof=0 默认陷阱 ====================
var1 = np.var(x)                                # 默认 ddof=0 (除以 n，有偏)
var2 = (1 / (n - 1)) * np.sum((x - mean1) ** 2) # 手动公式 (除以 n-1，无偏)
print(var1)  # 4.1224...
print(var2)  # 4.8095... (不相等！)

# 显式指定 ddof=1 得到无偏方差，与手动公式一致
var3 = np.var(x, ddof=1)
print(var3, var2)  # 均为 4.8095...

# ==================== 3. 大样本对照实验 (N=10000) ====================
N = 10000
x_large = np.random.randint(0, high=20, size=N)
var0 = np.var(x_large, ddof=0)  # 有偏
var1 = np.var(x_large, ddof=1)  # 无偏
print(var0, var1)               # N 很大时两者几乎完全相等
```

#### ✅ 复习速记

- **公式直觉**：均值代表中心，方差代表离散度；去均值实现平移不变性，平方消除正负抵消且处处可导。
- **工程避坑**：`np.var` 默认 `ddof=0`（有偏），`torch.var` 默认 `correction=1`（无偏，注意参数名不是 `ddof`），大样本下差异可忽略，小样本必须对齐。

---

<a id="l024"></a>
### L024. Random sampling and sampling variability（随机抽样与抽样变异性）

> 🎬 **课程直达**：[Udemy L024](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841952) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：11:18 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（统计直觉 / 大数据必要性）

#### 📌 核心内容详解

本节用生动的“测量黑山共和国（Montenegro）国民平均身高”思想实验，彻底解释了**为什么深度学习模型往往需要海量训练数据**。

1. **什么是 Sampling Variability（抽样变异性）？**
   - 黑山国民真实总体均值身高约为 `183.2 cm`，但随机抽一个人可能是 `160 cm`，再抽一个可能是 `192 cm`。
   - **定义**：从同一个总体中随机抽取不同样本，做完全相同的测量，得到的结果却彼此不同。因此**单个或极小样本往往是总体参数的极不可靠估计**。
   - **深度学习类比**：如果全宇宙的猫都像电子一样长得一模一样且拍照角度完全相同，我们只需要 1 张猫照片就能训练模型；但现实中猫的品种、姿态、光照千差万别（极高的抽样变异性），因此必须采集大量样本。

2. **抽样变异性的四大来源**
   1. **自然变异（Natural Variation）** ：生物与物理世界本身的个体差异；
   2. **测量噪声（Measurement Noise）** ：传感器/标尺精度有限；
   3. **混杂交互变量（Interacting Variables）** ：例如测身高时忽略年龄，把婴儿与成年人混在一起；
   4. **系统固有随机性（Stochasticity）** 。

3. **解决之道：Law of Large Numbers（大数定律）与无偏随机抽样**
   - **核心实验（Mike 的蒙特卡洛模拟）** ：从总体 `x`（总体均值 `1.625`）中反复进行 `nExpers = 10000` 次随机有放回抽样并计算样本均值：
     - 当每次抽样量 `size = 5` 时：样本均值分布很宽（从约 `-4` 到 `+6`），单次小样本可能高达 `4.6`（严重偏离总体均值）；
     - 当每次抽样量增大到 `size = 15` 时：样本均值分布显著变窄（收缩至约 `-2` 到 `+2`），紧密聚集在真实总体均值 `1.625` 周围！
   - **非随机/有偏抽样的危害**：如果训练数据抽样不具代表性（Biased Sampling），模型会学到系统性偏差，直接导致 **Overfitting（过拟合）** 与 **泛化能力（Generalizability）丧失**。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：**数据规模需求取决于数据变异性与任务复杂度**——简单合成数据可能 100 个样本就能训出极高准确率，而复杂自然图像（高抽样变异性）必须依赖大规模且**无偏随机采样**的数据集。

> 💡 **【科研与工程思维】** ：在划分训练集/测试集（Train/Test Split）与构建 Mini-batch 时，必须做随机打乱（`shuffle=True`），否则如果数据按类别排序，每个 batch 都是严重有偏样本，梯度估计会剧烈震荡甚至无法收敛。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_sampling.ipynb
import numpy as np
import matplotlib.pyplot as plt

# ==================== 1. 总体均值 vs 单次小样本均值 ====================
x = [1, 2, 4, 6, 5, 4, 0, -4, 5, -2, 6, 10, -9, 1, 3, -6]
popmean = np.mean(x)  # 总体均值 = 1.625

# 有放回随机抽取 5 个样本，每次运行结果都会剧烈波动
sample = np.random.choice(x, size=5, replace=True)
sampmean = np.mean(sample)
print('Population mean:', popmean)
print('Single sample mean:', sampmean)

# ==================== 2. 10,000 次蒙特卡洛抽样实验 ====================
nExpers = 10000
sampleMeans = np.zeros(nExpers)

for i in range(nExpers):
    # 实验变量：将 size=5 改为 size=15，直方图会明显变窄并向总体均值收拢！
    sample = np.random.choice(x, size=15, replace=True)
    sampleMeans[i] = np.mean(sample)

# 可视化样本均值分布与真实总体均值（品红色虚线）
plt.hist(sampleMeans, bins=40, density=True)
plt.plot([popmean, popmean], [0, .3], 'm--')
plt.ylabel('Count')
plt.xlabel('Sample mean')
plt.show()
```

#### ✅ 复习速记

- **抽样变异性**：不同样本测量值不同 → 增大样本量（大数定律）可显著压缩样本均值的估计方差。
- **采样红线**：必须保证随机无偏采样，否则必然引发过拟合与泛化失败。

---

<a id="l025"></a>
### L025. Reproducible randomness via seeding（随机种子与可复现随机性）

> 🎬 **课程直达**：[Udemy L025](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841958) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：08:37 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（工程实践必背）

#### 📌 核心内容详解

神经网络训练高度依赖随机性（权重随机初始化、数据打乱、Dropout 掩码等），这有助于跳出局部极小值；但在科研论文复现、代码共享与消融实验对比中，我们又需要**完全可复现的随机数序列**，这就靠 **Random Seed（随机种子）** 实现。

1. **NumPy 的两种设种机制对比**
   - **旧式全局设种**：`np.random.seed(17)` —— 修改全局随机数生成器状态，影响后续所有 `np.random.*` 调用。
   - **新式局部对象设种（更灵活推荐）** ：`randseed1 = np.random.RandomState(17)`（现代 NumPy 进一步推出了 `np.random.default_rng(17)`）。
     - 优势：可以同时维护多个互不干扰的局部随机流（`randseed1`、`randseed2`），且**不影响**外部未设种的全局 `np.random.randn()`。
     - 关键理解：同一个 `randseed1` 连续调用两次 `.randn(5)` 会给出两组**不同**的随机数，但只要**重新运行整个脚本/单元格**，这两组数的序列会**逐位精确复现**！

2. **PyTorch 设种机制与跨库隔离特性**
   - PyTorch 使用 `torch.manual_seed(17)`（类似旧式全局设种，作用于 PyTorch 内部生成器）。
   - **核心实验结论**： **`torch.manual_seed()` 不会传播到 NumPy！** 设了 PyTorch 种子后，调用 `np.random.randn(5)` 每次依然会变。两者拥有完全独立的随机数生成器！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> ⚠️ **【PyTorch / 深度学习避坑指南】** ：
> 1. **多库联动必须全设种**：如果你的数据预处理用了 Python `random` 和 `numpy`，模型训练用了 `torch`（含 GPU），想要完全复现实验，必须同时固定 `random.seed()`、`np.random.seed()`、`torch.manual_seed()` 以及 `torch.cuda.manual_seed_all()`。
> 2. **不要在正式对比实验里永远锁死同一个种子**：Mike 特别提醒，平时训练与评估模型时，我们反而希望跑多次**不同随机初始化**取均值，防止结果只是某个“幸运种子”的偶然现象！

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_randomseed.ipynb
import numpy as np
import torch

# ==================== 1. NumPy 旧式全局设种 ====================
np.random.seed(17)
print(np.random.randn(5))  # 每次重跑此段，输出完全相同
print(np.random.randn(5))  # 与上一行不同，但重跑时同样精确复现

# ==================== 2. NumPy 局部 RandomState（隔离作用域） ====================
randseed1 = np.random.RandomState(17)
randseed2 = np.random.RandomState(20210530)

print(randseed1.randn(5))  # 序列1第1次（同上面 seed=17 的第1行）
print(randseed2.randn(5))  # 序列2第1次
print(randseed1.randn(5))  # 序列1第2次（同上面 seed=17 的第2行）
print(randseed2.randn(5))  # 序列2第2次
print(np.random.randn(5))  # 全局随机流（原 Notebook 中独立运行此单元格时每次重跑都不同；若整段从头连跑则受第 1 段 np.random.seed(17) 影响）

# ==================== 3. PyTorch 设种（不影响 NumPy！） ====================
torch.manual_seed(17)
print(torch.randn(5))      # PyTorch 输出：每次重跑完全一致
print(np.random.randn(5))  # NumPy 输出：独立运行此单元格时每次重跑依然变化！
```

#### ✅ 复习速记

- **隔离铁律**：`torch.manual_seed()` 只管 PyTorch，不管 NumPy；局部 `RandomState` 只管自身实例，不污染全局。
- **科研规范**：复现/调试时锁种子，正式评估模型优劣时应换多个随机种子重复实验。

---

<a id="l026"></a>
### L026. The t-test（t 检验：用统计学严谨对比模型优劣）

> 🎬 **课程直达**：[Udemy L026](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841962) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：13:57 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（实验科学方法论）

#### 📌 核心内容详解

Mike 在整门课程中贯彻 **“实验驱动的深度学习（Experimental Approach）”** ——当你修改了网络架构或超参数，模型 A 跑了 20 次准确率均值 85%，模型 B 均值 82%，如何严谨判断 A 是**真的显著优于 B**，还是仅仅因为随机抽样波动？答案就是 **t-test（t 检验）** 。

1. **假设检验框架**
   - **Null Hypothesis（零假设 `H₀`）** ：两个模型表现**没有本质差异**，观测到的准确率差距纯属随机抽样变异性。
   - **Alternative Hypothesis（备择假设 `Hₐ`）** ：两个模型表现存在**统计显著差异**。
   - 目标：计算统计量检验是否具备足够强的证据**拒绝 `H₀`** （也可用于检验单个模型是否显著优于 50% 随机猜测基线）。

2. **t 统计量的直观公式**
   - **独立双样本 t 检验（`scipy.stats.ttest_ind` 默认等方差假设）** ：`t = (x̄₁ - x̄₂) / (s_p · √(1/n₁ + 1/n₂))`（若不假设等方差，则为 Welch's t 检验：`t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)`；课堂示意简写为 `t = (x̄ - ȳ) / SE`，其中单样本/配对检验的 `SE = s / √N`）。
   - **核心直觉**： **`t` 值 = 两组均值之差 ÷ 合并标准误（SE）** 。均值差越大、组内波动 `s` 越小、重复实验次数 `n₁, n₂` 越多，`|t|` 就越大，差异越显著！
   - **`t` 值的正负号**：只取决于输入顺序（`data1` 在前还是 `data2` 在前），本身无优劣之分。

3. **p-value（p 值）与显著性阈值 `p < 0.05`**
   - 将观测到的 `t` 值与零假设下的理论 `t` 分布对比，得到 `p` 值（在 `H₀` 成立的前提下，纯靠随机偶然观测到如此极端差异的概率）。
   - **判定标准**：
     - **`p < 0.05`** ：统计显著，拒绝 `H₀`，认为两个模型性能存在真实差异；
     - **`p ≥ 0.05`** ：无统计显著差异，两模型表现可视为相当（如 Mike 演示中把 `mu2` 从 `2` 调到 `1.2` 后，差异不再显著）。

4. **可视化小技巧（Jitter 抖动散点图）**
   - 直接把同组点画在同一 x 坐标（`0` 和 `1`）上会严重重叠；在 x 坐标上加微小随机噪声 `0 + np.random.randn(n1) / 15`（水平抖动），就能清晰展示整组数据的分布形态，并在标题中直接标注 `t` 值和 `p` 值。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】** ：很多初学者只跑 1 次训练，看到 Model A 准确率 `91.2%` > Model B `90.8%` 就宣称改进有效——这是极不严谨的！正确科研习惯是**多次独立重复实验 + 独立样本 t 检验（`scipy.stats.ttest_ind`）** ，确认 `p < 0.05` 才下结论。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_ttest.ipynb
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# ==================== 1. 生成两组模拟实验数据（如两模型多次运行的准确率） ====================
n1, n2 = 30, 40     # 两组实验重复次数（可以不同）
mu1, mu2 = 1, 2     # 两组真实总体均值

data1 = mu1 + np.random.randn(n1)
data2 = mu2 + np.random.randn(n2)

# ==================== 2. 独立样本 t 检验 ====================
# _ind = independent samples（独立样本 t 检验）
t, p = stats.ttest_ind(data1, data2)
print(f't = {t:.4f}, p = {p:.6f}')  # p < 0.05 表示存在统计显著差异

# ==================== 3. 带水平随机抖动 (Jitter) 的论文级散点图 ====================
fig = plt.figure(figsize=(10, 4))
plt.rcParams.update({'font.size': 12})

# 在 x=0 和 x=1 附近加入微小随机噪声防止点重叠
plt.plot(0 + np.random.randn(n1) / 15, data1, 'ro', markerfacecolor='w', markersize=14)
plt.plot(1 + np.random.randn(n2) / 15, data2, 'bs', markerfacecolor='w', markersize=14)
plt.xlim([-1, 2])
plt.xticks([0, 1], labels=['Group 1', 'Group 2'])
plt.title(f't = {t:.2f}, p={p:.3f}')
plt.show()
```

#### ✅ 复习速记

- **公式直觉**：`t` 值 = 均值之差 / 组内标准误；`p < 0.05` 拒绝零假设，说明两模型性能差异显著。
- **工具函数**：`t, p = scipy.stats.ttest_ind(data1, data2)`。

---

<a id="l027"></a>
### L027. Derivatives: intuition and polynomials（导数直觉、多项式求导与激活函数斜率）

> 🎬 **课程直达**：[Udemy L027](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841964) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：16:39 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 梯度下降前置）

#### 📌 核心内容详解

本节用零门槛的几何直觉拆解微积分核心——**Derivative（导数）** ，并提前预览了深度学习中两大明星激活函数（**ReLU** 与 **Sigmoid**）的导数形态。

1. **导数的本质直觉：切线斜率（变化率）**
   - 导数衡量当输入 `x` 发生微小变化时，输出 `f(x)` 变化的**方向与快慢**，几何上就是曲线在每一点的**斜率（Slope）** ：
     - 曲线上升 → 导数 `> 0`；
     - 曲线下降 → 导数 `< 0`；
     - 曲线水平不变 → 导数 `= 0`。

2. **深度学习两大激活函数及其导数直觉（埋下重要伏笔！）**
   - **ReLU**：`f(x) = max(0, x)`
     - 当 `x < 0` 时，曲线完全水平 → 导数恒为 **`0`** ；
     - 当 `x > 0` 时，曲线是斜率为 1 的直线 `y = x` → 导数恒为 **`1`** 。
   - **Sigmoid**：`σ(x) = 1 / (1 + e⁻ˣ)`（S 型曲线，值域 `(0, 1)`），其导数解析式为 `σ'(x) = σ(x) · (1 - σ(x))`：
     - 全程单调递增 → 导数**恒大于 0**；
     - 在 `x = 0` 处最陡峭（`σ(0) = 0.5`），导数达到最大值 **`0.5 × 0.5 = 0.25`** （形状像钟形高斯曲线；对比 `Tanh` 激活函数的导数 `1 - tanh²(x)`，其最大值为 **`1.0`** ）；
     - 在两端（`x → ±∞`）趋于平坦，导数**趋近于 0**（这是后续引发 **Vanishing Gradient（梯度消失）** 的根源！）。

3. **多项式求导法则（Power Rule）**
   - 记号：`d/dx` 或撇号 `f'(x)`。
   - 公式： **`d/dx (a · xⁿ) = n · a · xⁿ⁻¹`** （口诀：**指数落下来乘系数，原指数减 1**）。
   - 示例：`(x²)' = 2x`；`(x³)' = 3x²`；`(3x³)' = 9x²`；`(2x²)' = 4x`。

4. **为什么深度学习必须用导数？**
   - 训练神经网络的目标被数学化为一个 **Error / Loss Function（误差/损失函数）** ；
   - 最小化误差 = 最高准确率；
   - **导数指明了在误差曲面（Loss Landscape）上往哪个方向调整模型权重才能让误差下降**——这正是下一章 **Gradient Descent（梯度下降）** 的核心引擎！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：对比 ReLU 与 Sigmoid 的导数幅度——ReLU 在正半轴导数恒为 `1`，而 Sigmoid 导数最大值只有 `0.25` 且两端趋近于 `0`。在深层网络反向传播连乘时，Sigmoid 会导致梯度指数级衰减（梯度消失），这正是现代深度网络首选 ReLU 系列激活函数的数学根源！

> 💡 **【科研与工程思维】** ：本节引入的 `SymPy`（符号数学库）仅用于教学演示与可视化解析导数，实际深度学习训练中无需手写符号求导，PyTorch 的 **Autograd（自动微分）** 会自动高效完成所有求导。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_derivatives1.ipynb
import numpy as np
import matplotlib.pyplot as plt
import sympy as sym
import sympy.plotting.plot as symplot

# ==================== 1. 多项式符号求导与绘图 ====================
x = sym.symbols('x')
fx = 2 * x**2            # 定义函数 f(x) = 2x^2
df = sym.diff(fx, x)     # 符号求导 -> 4*x

print(fx)                # 2*x**2
print(df)                # 4*x

symplot(fx, (x, -4, 4), title='The function')
plt.show()
symplot(df, (x, -4, 4), title='Its derivative')
plt.show()

# ==================== 2. 对比 ReLU 与 Sigmoid 及其导数 ====================
relu = sym.Max(0, x)
sigmoid = 1 / (1 + sym.exp(-x))

# 绘制原函数
p = symplot(relu, (x, -4, 4), label='ReLU', show=False, line_color='blue')
p.extend(symplot(sigmoid, (x, -4, 4), label='Sigmoid', show=False, line_color='red'))
p.legend = True
p.title = 'The functions'
p.show()

# 绘制导函数（可直观看到 ReLU 导数为 0/1 阶跃，Sigmoid 导数呈最大值为 0.25 的钟形）
p = symplot(sym.diff(relu), (x, -4, 4), label='df(ReLU)', show=False, line_color='blue')
p.extend(symplot(sym.diff(sigmoid), (x, -4, 4), label='df(Sigmoid)', show=False, line_color='red'))
p.legend = True
p.title = 'The derivatives'
p.show()
```

#### ✅ 复习速记

- **几何直觉**：导数 = 切线斜率；正值上升、负值下降、零值平坦。
- **求导口诀**：`(a · xⁿ)' = n · a · xⁿ⁻¹`；ReLU 正半轴斜率恒为 `1`，Sigmoid 斜率峰值仅 `0.25`。

---

<a id="l028"></a>
### L028. Derivatives find minima（用导数寻找极小值与梯度消失预警）

> 🎬 **课程直达**：[Udemy L028](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841966) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：08:32 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 梯度下降与梯度消失原理）

#### 📌 核心内容详解

高维损失函数无法用肉眼画图找最低点，必须借助导数定位极值。本节精准区分了**导数为 0 的三种临界点（Critical Points）** ，并首次引出深度学习头号难题之一——**Vanishing Gradient（梯度消失）** 。

1. **寻找极值点的标准微积分流程**
   - 第 1 步：对函数 `f(x)` 求导得 `f'(x)`；
   - 第 2 步：令导数等于 0（`f'(x) = 0`）并求解 `x`——所有局部极小值（Local Minima）与局部极大值（Local Maxima）处，导数必定为 `0`（称为 **Critical Points / 临界点**）。

2. **如何区分导数为 0 的三种情况？（核心必背！）**

```text
  临界点类型 (f'(x) = 0)     左侧导数 f'(x⁻)    右侧导数 f'(x⁺)     曲线形态直观图示
  ──────────────────────────────────────────────────────────────────────────────
  1. 局部极小值 (Minimum)         < 0 (下降)        > 0 (上升)         ╲   ╱   (谷底)
                                                                        ╰─╯
  2. 局部极大值 (Maximum)         > 0 (上升)        < 0 (下降)          ╭─╮
                                                                       ╱   ╲   (山顶)
  3. 平坦区 / 鞍点 (Saddle)       同号或 ≈ 0        同号或 ≈ 0        ───●───  (既非极大也非极小！)
```

3. **第三种情况的致命隐患：Vanishing Gradient（梯度消失）**
   - 当参数落入既非极小值也非极大值的**平坦高原区（Flat Region / Saddle Point）** 时，导数 `f'(x) ≈ 0`。
   - 梯度下降算法依赖导数决定移动步长：导数为 0 意味着模型“以为自己已经到达谷底”，权重停止更新，训练彻底卡死！这就是 **Vanishing Gradient（梯度消失）** 的几何直觉（Mike 预告后续会讲多种简单有效的解决技巧）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：`f'(x) = 0` 只是局部极小值的**必要条件，而非充分条件**！它可能是极小值（左负右正）、极大值（左正右负），也可能是平坦高原/鞍点（引发梯度消失）。

> 🎯 **【高频面试】** ：在高维神经网络损失曲面上，训练卡在梯度接近 0 的地方，更常见的是局部极小值还是鞍点（Saddle Point）？答案是**鞍点**（高维空间中所有维度同时满足左负右正的概率极低，绝大多数临界点都是鞍点），这也是需要 Momentum、Adam 等现代优化器的重要原因。

#### 💻 官方 PyTorch / Python 核心代码

本节为纯几何原理与动态切线演示（Wikipedia 动图解析），无对应官方 Jupyter Notebook 代码。

#### ✅ 复习速记

- **判别口诀**：导数为 0 看左右——**左负右正是极小，左正右负是极大，平坦不变是鞍点/梯度消失陷阱**。

---

<a id="l029"></a>
### L029. Derivatives: product and chain rules（乘法法则与链式法则）

> 🎬 **课程直达**：[Udemy L029](https://www.udemy.com/course/deeplearning_x/learn/lecture/27841968) ｜ 📂 **所属章节**：Section 5: Math, numpy, PyTorch ｜ ⏱️ **时长**：10:00 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 反向传播数学引擎 / 高频面试）

#### 📌 核心内容详解

简单函数的加法求导非常直观：`[f(x) + g(x)]' = f'(x) + g'(x)`。但神经网络是海量函数**相乘与层层嵌套（复合）** 的庞然大物，这就必须用到微积分两大核心法则——**Product Rule（乘法法则）** 与 **Chain Rule（链式法则）** 。

1. **Product Rule（乘法法则）**
   - **常见直觉误区（错误！）** ：`(f · g)' ≠ f' · g'`。
   - **正确公式**： **`(f · g)' = f' · g + f · g'`** （前导乘后不导 + 前不导乘后导）。

2. **Chain Rule（链式法则）—— Backpropagation（反向传播）的数学灵魂！**
   - **适用场景**：嵌套/复合函数 `f(g(x))`（一个函数套在另一个函数内部，就像神经网络的 `Layer3(Layer2(Layer1(x)))`）。
   - **核心公式**： **`d/dx [f(g(x))] = f'(g(x)) · g'(x)`** （外层先求导并保持内层原样，再乘以内层函数的导数）。
   - **Mike 的手算例题**：设 `g(x) = x² + 4x³`，外层 `f(g) = (g)⁵ = (x² + 4x³)⁵`，则：
     - 外层求导（保持内层不动）：`5 · (x² + 4x³)⁴`
     - 乘以内层求导：`· (2x + 12x²)`
     - 合并结果：`5(x² + 4x³)⁴ · (2x + 12x²) = (10x + 60x²)(x² + 4x³)⁴`。

```text
  链式法则与深度学习反向传播 (Backpropagation) 的直接映射：

  前向传播 (复合函数嵌套):   x ──▶ g(x) [第1层] ──▶ f(g(x)) [第2层] ──▶ Loss L
  反向传播 (链式法则连乘):   ∂L/∂x  ◀──  (∂L/∂f) × (∂f/∂g) × (∂g/∂x)
```

3. **Mike 的核心宽心丸（Take-home Message）**
   - 复合交互函数的手算求导很快就会变得反直觉且极其繁琐；
   - **好消息**：在深度学习实战中，**PyTorch 的自动微分引擎（Autograd）会在底层以极高的速度和精度自动执行链式法则**，我们无需手推上百层的导数公式，只需理解链式法则的本质并专注于架构设计与实验思维！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】** ：**链式法则 = 反向传播算法（Backpropagation）的数学本质**。神经网络每一层都是上一层的复合函数，误差梯度正是通过链式法则从输出层逐层连乘传回输入层的（也正因连乘，若每层导数都 `< 1` 如 Sigmoid 的 `≤ 0.25`，就会发生梯度消失；若每层导数 `> 1`，就会发生梯度爆炸！）。

> 💡 **【科研与工程思维】** ：利用 `IPython.display.display()` 配合 `SymPy` 可以将公式渲染为出版级排版，平时推导或验证复杂自定义 Loss 梯度时非常实用。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: math/DUDL_math_derivatives2.ipynb
import numpy as np
import sympy as sym
from IPython.display import display  # 让 SymPy 公式以美观的数学排版输出

x = sym.symbols('x')

# ==================== 1. 乘法法则 (Product Rule) 验证 ====================
fx = 2 * x**2
gx = 4 * x**3 - 3 * x**4

# 分别求导
df = sym.diff(fx)
dg = sym.diff(gx)

# 手动应用乘法法则 vs 错误直觉 vs SymPy 自动求导
manual      = df * gx + fx * dg     # 正确：f'g + fg'
thewrongway = df * dg               # 错误：f' * g'
viasympy    = sym.diff(fx * gx)     # SymPy 自动验证

print('Manual product rule:')
display(manual)
print('Via sympy (与 manual 完全等价):')
display(viasympy)
print('The wrong way (结果完全错误):')
display(thewrongway)

# ==================== 2. 链式法则 (Chain Rule) 验证 ====================
gx = x**2 + 4 * x**3
fx = (gx)**5                        # 嵌套复合函数 f(g(x))

print('The composite function:')
display(fx)
print('Its derivative via chain rule:')
display(sym.diff(fx))               # (60*x**2 + 10*x)*(4*x**3 + x**2)**4
```

#### ✅ 复习速记

- **两大法则**：乘法法则 `(fg)' = f'g + fg'`；链式法则 `[f(g(x))]' = f'(g(x)) · g'(x)`。
- **核心意义**：链式法则是反向传播（Backpropagation）的数学引擎，PyTorch Autograd 在底层全自动执行这一过程。


---

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 1 章](./01_第1章_课程导学与深度学习核心概念.md) ｜ [➡️ 下一章：第 3 章](./03_第3章_梯度下降核心原理与实验.md)

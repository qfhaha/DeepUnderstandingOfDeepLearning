# 第 7 章：前馈神经网络（FFNs）与 MNIST 实战

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 6 章](./06_第6章_超参数激活函数与优化器.md) ｜ [➡️ 下一章：第 8 章](./08_第8章_数据工程模型评估与FFN里程碑.md)

> 📖 **所属课程**：[Mike X Cohen《A Deep Understanding of Deep Learning (with Python intro)》](https://www.udemy.com/course/deeplearning_x/)  
> 📌 **本章范围**：`L105` – `L116`（共 **12 节**） ｜ ⏱️ **累计时长**：2 小时 14 分 42 秒 ｜ 💻 **统计**：10 段 PyTorch/Python 代码 + 7 张架构/张量图示  
> 📂 **对应原课章节**：Section 11: FFNs (Feed-Forward Networks)  
> 🎯 **本章主线**：Sec 11：MNIST 手写数字识别、网络深度/宽度/归一化/批大小/移位鲁棒性实验与二进制化分析

---

## 📑 本章课时导航

- [L105. What are fully-connected and feedforward networks?（什么是全连接网络与前馈网络？）](#l105) `(04:57)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844612)
- [L106. The MNIST dataset（MNIST 手写数字数据集深度探索）](#l106) `(12:33)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844616)
- [L107. FFN to classify digits（使用前馈神经网络实现 MNIST 数字分类）](#l107) `(22:20)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844618)
- [L108. CodeChallenge: Binarized MNIST images（代码挑战：二值化 MNIST 图像实验）](#l108) `(05:24)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844624)
- [L109. CodeChallenge: Data normalization（代码挑战：训练/测试集归一化尺度不一致的灾难与几何解释）](#l109) `(16:16)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844626)
- [L110. Distributions of weights pre- and post-learning（训练前后权重分布的动态演化）](#l110) `(14:48)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844628)
- [L111. CodeChallenge: MNIST and breadth vs. depth（代码挑战：MNIST 上的网络宽度 vs. 深度扫描实验）](#l111) `(12:35)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844630)
- [L112. CodeChallenge: Optimizers and MNIST（代码挑战：优化器 × 学习率对数扫描实验）](#l112) `(07:06)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844632)
- [L113. Scrambled MNIST（像素打乱的 MNIST 实验：揭示 FFN 空间盲区）](#l113) `(08:00)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844634)
- [L114. Shifted MNIST（平移 MNIST 实验：暴露 FFN 缺乏平移不变性的致命短板）](#l114) `(11:25)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844636)
- [L115. CodeChallenge: The mystery of the missing 7（代码挑战：消失的数字 7——分布外 OOD 样本行为探究）](#l115) `(10:47)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844646)
- [L116. Universal approximation theorem（万能近似定理：深度学习的理论基石）](#l116) `(08:31)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844650)

---

<a id="l105"></a>
### L105. What are fully-connected and feedforward networks?（什么是全连接网络与前馈网络？）

> 🎬 **课程直达**：[Udemy L105](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844612) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：04:57 ｜ 🏷️ **重要程度**：⭐⭐⭐（核心概念 / 术语辨析）

#### 📌 核心内容详解

1. **术语辨析：为什么 “Fully-Connected（全连接）” 和 “Feedforward（前馈）” 在严格意义上都是略显模糊的简称？**
   - **Fully-Connected Network（FCN，全连接网络）的“名不副实”**：在深度学习语境下，人们说“全连接网络”，指的是 **第 N 层的每一个神经元都连接到第 N+1 层的每一个神经元**。但 Mike 从神经科学（Neuroscience）视角指出，真正的“全连接”应该是网络中任意两个神经元之间无论跨层还是同层、无论前向还是后向都互相连接。因此，深度学习里的全连接其实是 **Fully Feedforward Connected Network（FFCN，全前馈连接网络）** 的简称。
   - **Feedforward Network（FFN，前馈网络）的隐含前提**：“前馈”仅描述 **前向传播（Forward Propagation）** 阶段——激活信号（Activation）严格从输入层流向隐藏层再到输出层，没有循环或同层连接。但在训练阶段，所有监督学习网络都依赖 **Backpropagation（反向传播）**，误差梯度信息实际上是在网络中 **反向流动** 的（只是发生在学习过程的另一阶段）。

```text
深度学习语境下的 FFN（实为 FFCN）          神经科学语境下的真正“全连接”
Input     Hidden     Output                Input     Hidden     Output
 (o) ──┬──> (o) ──┬──> (o)                  (o) <───> (o) <───> (o)
       ├──> (o) ──┤                          ↕  ╲   ╱  ↕  ╲   ╱  ↕
 (o) ──┴──> (o) ──┴──> (o)                  (o) <───> (o) <───> (o)
前向激活：左 → 右（无同层/跳跃/反馈边）      任意节点两两互联，包含同层与反向连接
反向传播：右 → 左（仅在训练更新权重时）
```

2. **为什么要专门用一整章深挖 FFN？**
   - 在本课中，FFN 本质上就是前面章节学过的 **ANN（Artificial Neural Network，人工神经网络）** 的进阶延伸（Mike 调侃只是不想把章节命名为枯燥的 “ANN Part 2”）。
   - **万法归宗的底层基石**：后续所有令人惊艳的高级深度学习架构——无论是 **CNN（卷积神经网络）**、**RNN（循环神经网络）**、**GAN（生成对抗网络）** 还是 **VAE（变分自编码器）**——其底层核心本质上都是标准 FFN 加上特定的结构约束、权重共享或训练技巧。把 FFN 吃透，后续高阶架构就能触类旁通。
   - 本章另一大主线是引入计算机视觉与机器学习史上最经典的入门基准数据集—— **MNIST 手写数字数据集**，通过一系列对照实验全方位解剖 FFN 的行为特征与局限性。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：深度学习中常混用的 `ANN`、`MLP（多层感知机）`、`FFN（前馈网络）`、`FCN（全连接网络）` 在多数语境下指代同一类由 `nn.Linear` 堆叠而成的全前馈连接架构（注意：在计算机视觉语义分割领域，FCN 特指 Fully Convolutional Network 全卷积网络，阅读论文时需结合上下文区分）。

> 💡 **【科研与工程思维】**：不要急于跳过“基础的 FFN”去追逐复杂的大模型或花哨架构。FFN 是理解权重演化、归一化尺度效应、容量（深度 vs 宽度）、优化器动力学以及空间不变性缺失的最佳“实验培养皿”。

#### 💻 官方 PyTorch / Python 核心代码

> ℹ️ 本节为纯概念与术语导论，无对应代码 Notebook。

#### ✅ 复习速记

- **术语辨析**：深度学界口中的“全连接”实际是指“相邻层之间全前馈连接（FFCN）”；“前馈”仅指前向推理的激活流向，训练时的反向传播依然是信息逆向流动。
- **架构地位**：FFN 是 CNN、RNN、GAN、VAE 等一切高级深度网络的基础母体，也是本章系统探索 MNIST 实验的核心载体。

---

<a id="l106"></a>
### L106. The MNIST dataset（MNIST 手写数字数据集深度探索）

> 🎬 **课程直达**：[Udemy L106](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844616) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：12:33 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（数据集认知 / 实验探索）

#### 📌 核心内容详解

1. **MNIST 数据集的背景与历史地位**
   - **内容**：包含 0 到 9 共 10 个类别的手写数字灰度图像（完整版约 70,000 张：60,000 训练 + 10,000 测试；Google Colab 自带的 `sample_data/mnist_train_small.csv` 包含 **20,000 张** 样本，约占完整集的四分之一）。
   - **历史演进**：人类识别这些手写数字轻而易举（极少数书写极其潦草的样本除外，如像桌子一样的 “7” 或像字母 S 的 “5”），但早期传统算法表现惨淡——线性分类器错误率高达 `7.6%`（准确率仅 `92.4%`），在真实金融/邮政应用中完全不可接受。
   - **深度学习的变革**：现代 CNN 在 MNIST 上的错误率已低至 `0.17%`（准确率 `99.83%`），达到甚至逼近人类极限。因此 **MNIST 已不再适合作为前沿 SOTA 架构的评测基准**，但它依然是每位深度学习学习者的“成人礼（Rite of Passage）”与绝佳教学实验平台。

2. **数据结构解析：人类视角 vs. FFN 视角**
   - 加载 `mnist_train_small.csv` 得到的矩阵形状为 `(20000, 785)`：
     - 第 `0` 列：`labels`（真实数字标签 `0~9`），形状 `(20000,)`；
     - 第 `1~784` 列：`data`（像素灰度值 `0~255`），形状 `(20000, 784)`。
   - **视觉 vs 向量化**：每张图本是 `28 × 28` 的二维矩阵，但喂给 FFN 时必须展平（Flatten）为长度 `784` 的一维向量。对人类而言，画出这 784 个点的折线/散点图完全无法辨认数字，但 FFN 正是从这一维数值序列的统计组织结构中学习到数字类别的映射。

```text
原始 CSV 矩阵 (20000, 785)
 ├── 第 0 列 ───────> labels (20000,)       [数字标签: 0, 1, ..., 9]
 └── 第 1~784 列 ──> data   (20000, 784)
                       ├── 人类视角: reshape(28, 28) → 二维灰度图像
                       └── FFN 视角: 784 维一维像素强度向量 [x₁, x₂, ..., x₇₈₄]
```

3. **探索性数据分析（EDA）：同类数字（以 “7” 为例）的变异性与相关性**
   - Mike 提取出数据集中所有的数字 “7”（`np.where(labels==7)[0]`），计算任意两张 “7” 之间的皮尔逊相关系数矩阵 `C = np.corrcoef(data[the7s, :])`，并绘制上三角唯一相关系数的直方图以及所有 “7” 的像素均值图。
   - **实证发现**：
     - 两两 “7” 之间的像素相关性直方图峰值仅在 **0.4 左右**，分布跨度很大（有的 “7” 带横杠，有的带勾，倾斜度各异）。
     - **核心启示**：由于同类样本间存在显著的像素级变异性，模型 **绝不可能靠死记硬背“某几个固定像素点亮就是 7”的精确模板匹配** 来获得高准确率；模型必须学到跨像素之间更抽象的组合与交互关系（同时均值图清晰呈现 “7” 的轮廓，证明类内仍存在可学习的统计共性）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：**动手建模型之前，永远先做数据探索（EDA）！** 检查矩阵维度、确认标签所在列、可视化原始样本、观察类内方差与相关性，能让你在训练前就对任务难度和模型所需表达能力建立直觉。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：使用 Colab 内置 `mnist_train_small.csv` 时，务必在第一时间将第 0 列标签剥离出来（`labels = data[:, 0]; data = data[:, 1:]`）。如果不小心把标签列留在了特征矩阵里（785 列直接送进网络），会发生严重的 **Data Leakage（数据泄漏）**，模型准确率瞬间虚高到 100% 却毫无意义！

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_aboutMNIST.ipynb
import numpy as np
import matplotlib.pyplot as plt

# 1. 导入 Colab 内置的 MNIST 小型数据集 (20000, 785)
data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')

# 提取第 0 列作为标签，剩余 784 列作为像素特征
labels = data[:, 0]      # shape: (20000,)
data   = data[:, 1:]     # shape: (20000, 784)

# 2. 可视化：人类视角 (28x28 图像) vs FFN 视角 (784 维向量)
fig, axs = plt.subplots(3, 4, figsize=(10, 6))
for ax in axs.flatten():
    randimg2show = np.random.randint(0, high=data.shape[0])
    img = np.reshape(data[randimg2show, :], (28, 28))  # 必须 reshape 回 28x28
    ax.imshow(img, cmap='gray')
    ax.set_title('The number %i' % labels[randimg2show])
plt.suptitle('How humans see the data', fontsize=20)
plt.tight_layout(rect=[0, 0, 1, .95])
plt.show()

# FFN 实际看到的是一维强度序列：ax.plot(data[randimg2show, :], 'ko')

# 3. 探索数字 "7" 的类内相关性与均值模板
the7s = np.where(labels == 7)[0]
print(data[the7s, :].shape)  # 查看数据集中共有多少张 "7"

# 计算所有 "7" 两两之间的空间像素相关系数矩阵
C = np.corrcoef(data[the7s, :])

fig, ax = plt.subplots(1, 3, figsize=(16, 6))
ax[0].imshow(C, vmin=0, vmax=1)
ax[0].set_title("Correlation across all 7's")

# 提取上三角（不含对角线 k=1）的所有唯一相关系数绘制直方图
uniqueCs = np.triu(C, k=1).flatten()
ax[1].hist(uniqueCs[uniqueCs != 0], bins=100)
ax[1].set_title('All unique correlations')
ax[1].set_xlabel("Correlations of 7's")
ax[1].set_ylabel('Count')

# 将所有 "7" 按像素求平均并还原为 28x28 图像
aveAll7s = np.reshape(np.mean(data[the7s, :], axis=0), (28, 28))
ax[2].imshow(aveAll7s, cmap='gray')
ax[2].set_title("All 7's averaged together")
plt.tight_layout()
plt.show()
```

#### ✅ 复习速记

- MNIST 单张图像为 `28 × 28 = 784` 像素；Colab 的 `mnist_train_small.csv` 共有 20,000 行 × 785 列（第 0 列为标签）。
- 同类手写数字（如所有 “7”）两两像素相关性峰值仅约 `0.4`，说明像素模板差异很大，分类器必须学习抽象特征组合而非死记硬背单像素位置。

---

<a id="l107"></a>
### L107. FFN to classify digits（使用前馈神经网络实现 MNIST 数字分类）

> 🎬 **课程直达**：[Udemy L107](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844618) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：22:20 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战 / 里程碑项目）

#### 📌 核心内容详解

1. **网络架构设计与维度约束**
   - 本节搭建了一个简洁的四层全连接网络（输入映射 + 2 个隐藏层 + 输出层），在仅使用 1/4 数据集与基础 SGD 优化器的条件下，测试集准确率即可达到 **~95%**（远超 10 分类随机猜测基准 `10%`）。
   - **硬约束 vs 可调超参数**：输入维度 **必须为 784**（匹配像素数），输出维度 **必须为 10**（匹配 0~9 类别数）；中间隐藏层数与节点数（如 `64 → 32 → 32`）均可自由调整。

```text
MNIST 分类 FFN 前向传播张量流（batch_size = B = 32）
输入 X [B, 784]
  │  nn.Linear(784, 64) + F.relu
  ▼  [B, 64]
隐藏层 fc1
  │  nn.Linear(64, 32)  + F.relu
  ▼  [B, 32]
隐藏层 fc2
  │  nn.Linear(32, 32)  + F.relu
  ▼  [B, 32]
输出层 output
  │  nn.Linear(32, 10)  + torch.log_softmax(..., axis=1)
  ▼  ŷ [B, 10]（对数概率） ──> nn.NLLLoss(ŷ, y)
```

2. **Log-Softmax vs. 常规 Linear-Softmax 的关键优势**
   - 数学定义：`log_softmax(zᵢ) = ln( exp(zᵢ) / Σⱼ exp(zⱼ) )`（PyTorch 默认采用自然对数 `ln`）。
   - **为什么在多分类（如 10 分类）任务中强烈推荐 `log_softmax`？**
     1. **拉大错误惩罚梯度**：当正确类别的预测概率接近 0 时，对数函数将其映射为绝对值极大的负数，提供更强的惩罚信号与梯度，加速类别分离；
     2. **数值稳定性（Numerical Stability）**：训练后模型对错误类别的概率常低至 `10⁻¹⁹`（逼近浮点机精度下溢边界），而 PyTorch 的 `log_softmax` 底层采用 **LogSumExp 技巧**（`zᵢ - c - ln(Σⱼ exp(zⱼ - c))`，其中 `c = max(z)`）直接从 logits 计算平缓的负对数概率（如 `-43.7`），从根源避免指数上溢与概率下溢。
   - **对照实验结论**：保持网络架构、超参数与 `nn.NLLLoss()` 完全不变，训练 10 个 epoch，使用普通 `softmax` 测试准确率仅约 `77%`，而换成 `log_softmax` 后飙升至 `95%+`（视频口误念成 76%，图上清晰显示跃升至 95%+，训练集逼近 100%）。需注意：`nn.NLLLoss()` 的数学定义是 `-input[y]`，它严格假设输入已是 **对数概率**；若直接喂入普通 `softmax` 概率，优化目标就退化为线性 `-p_y` 而非真正的负对数似然 `-ln(p_y)`，导致惩罚力度不足、收敛变慢。

3. **数据预处理与 PyTorch Pipeline 四步走**
   - **归一化**：`dataNorm = data / np.max(data)` 将 `[0, 255]` 线性缩放到 `[0, 1]`。Mike 用直方图展示了一个有趣现象：在线性 y 轴下看起来只有 `0` 和 `255`（因为绝大多数背景像素是 0，量级达 `10⁷`）；切换为对数坐标 `ax[0].set_yscale('log')` 后，才能看到中间灰度值其实分布丰富。
   - **四步标准流**：转 Tensor（特征 `.float()`，分类标签必须 `.long()` 即 `int64`）→ `train_test_split(test_size=0.1)`（18,000 训练 / 2,000 测试）→ `TensorDataset` → `DataLoader`（训练集 `batch_size=32, shuffle=True, drop_last=True`；测试集一次性加载全部 2,000 张）。

4. **模型诊断与错误分析（Error Analysis）**
   - **未训练模型健全性检查（Sanity Check）**：先送入一个 batch，确认输出形状为 `[32, 10]`，输出值全在 `-2.3` 左右；因为 `ln(0.1) ≈ -2.3026`，对其做 `torch.exp(yHat)` 还原概率，每类均约 `0.1`（10% 均匀随机猜测），证明前向通路无误。
   - **训练后错误样本解剖**：通过 `errors = np.where(torch.max(predictions, axis=1)[1] != y)[0]` 找出所有错分样本，同步画出 **原图** 与 **`np.exp(predictions)` 概率柱状图**。可以看到：某些被错判的 “6” 确实长得像 “4”，但模型依然给真实类别留了一定概率证据；而真正模糊难辨的笔迹则会呈现多个类别分散竞争的概率分布。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：PyTorch 多分类损失函数的两种等价黄金搭档：
> - **方案 A（工程最常用）**：模型 `forward` 直接输出原始 logits（不加任何 softmax），搭配 `nn.CrossEntropyLoss()`（其内部自动融合了数值稳定的 `LogSoftmax + NLLLoss`）。
> - **方案 B（本节用于直观查看概率）**：模型 `forward` 末尾显式加上 `torch.log_softmax(self.output(x), axis=1)`，搭配 `nn.NLLLoss()`（负对数似然损失）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **切勿重复 Softmax！** 如果模型末尾写了 `log_softmax` 或 `softmax`，千万不要再配 `nn.CrossEntropyLoss()`，否则会对概率再做一次 softmax，导致梯度严重畸变！
> 2. **标签类型必须是 `torch.long`（int64）**：`nn.CrossEntropyLoss` 与 `nn.NLLLoss` 都严格要求目标标签 `y` 为 1D 整型张量，若写成 `.float()` 会直接报错。
> 3. **为什么本节故意用 `SGD(lr=0.01)` 而非 `Adam`？**：Mike 解释这是刻意“放慢学习节奏”，如果直接上 Adam，模型太快收敛到极高准确率，反而掩盖了后续超参数、归一化与激活函数实验的对比效应。

> ⚠️ **【PyTorch 2.x / 现代规范提示】**：
> - **维度参数名**：课堂代码中沿用了 NumPy 风格的 `axis=1`（如 `torch.log_softmax(..., axis=1)`），PyTorch 官方标准参数名为 `dim=1`。
> - **梯度清零与推理模式**：PyTorch 2.0+ 中 `optimizer.zero_grad(set_to_none=True)` 已成为默认高效写法；评估/推理阶段建议养成 `net.eval()` 联用 `with torch.inference_mode():`（比 `torch.no_grad()` 更轻量，训练前切回 `net.train()`）的习惯——一旦后续引入 Dropout 或 BatchNorm，漏写 `net.eval()` 会导致严重指标偏差。
> - **跨设备标量与数组导出**：记录准确率时建议写 `.item()`（如 `100 * torch.mean(matches).item()`），绘图转 NumPy 时统一用 `.detach().cpu().numpy()`，避免模型迁至 GPU 后 `np.mean()` / `np.exp()` 直接报设备类型错误。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_FFNonMNIST.ipynb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. 导入与归一化 [0, 255] -> [0, 1]
data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')
labels = data[:, 0]
data   = data[:, 1:]
dataNorm = data / np.max(data)

# 2. 转为 Tensor、划分训练/测试集、构建 DataLoader
dataT   = torch.tensor(dataNorm).float()
labelsT = torch.tensor(labels).long()  # 必须为 int64 (long)

train_data, test_data, train_labels, test_labels = train_test_split(
    dataT, labelsT, test_size=.1
)
train_data = TensorDataset(train_data, train_labels)
test_data  = TensorDataset(test_data, test_labels)

batchsize    = 32
train_loader = DataLoader(train_data, batch_size=batchsize, shuffle=True, drop_last=True)
test_loader  = DataLoader(test_data, batch_size=test_data.tensors[0].shape[0])

# 3. 定义 FFN 模型、NLLLoss 与 SGD 优化器
def createTheMNISTNet():
    class mnistNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input  = nn.Linear(784, 64)
            self.fc1    = nn.Linear(64, 32)
            self.fc2    = nn.Linear(32, 32)
            self.output = nn.Linear(32, 10)

        def forward(self, x):
            x = F.relu(self.input(x))    # [B, 64]
            x = F.relu(self.fc1(x))      # [B, 32]
            x = F.relu(self.fc2(x))      # [B, 32]
            # 显式输出 log-softmax，配合 NLLLoss 使用
            return torch.log_softmax(self.output(x), axis=1)  # [B, 10]

    net       = mnistNet()
    lossfun   = nn.NLLLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=.01)
    return net, lossfun, optimizer

# 4. 完整训练循环（60 epochs）
def function2trainTheModel():
    numepochs = 60
    net, lossfun, optimizer = createTheMNISTNet()
    losses   = torch.zeros(numepochs)
    trainAcc = []
    testAcc  = []

    for epochi in range(numepochs):
        batchAcc, batchLoss = [], []
        for X, y in train_loader:
            yHat = net(X)
            loss = lossfun(yHat, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batchLoss.append(loss.item())
            matches = (torch.argmax(yHat, axis=1) == y).float()
            batchAcc.append(100 * torch.mean(matches))

        trainAcc.append(np.mean(batchAcc))
        losses[epochi] = np.mean(batchLoss)

        # 评估测试集（建议包裹 with torch.no_grad():）
        X, y = next(iter(test_loader))
        with torch.no_grad():
            yHat = net(X)
        testAcc.append(100 * torch.mean((torch.argmax(yHat, axis=1) == y).float()))

    return trainAcc, testAcc, losses, net

trainAcc, testAcc, losses, net = function2trainTheModel()

# 5. 错误分析：定位错分样本并可视化其概率分布与原图
X, y = next(iter(test_loader))
predictions = net(X).detach()  # shape: [2000, 10]（log 概率）
errors = np.where(torch.max(predictions, axis=1)[1] != y)[0]

sample2show = 10
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
# 用 np.exp() 将 log_softmax 还原为 [0, 1] 概率
ax[0].bar(range(10), np.exp(predictions[errors[sample2show]]))
ax[0].set_xticks(range(10))
ax[0].set_xlabel('Number')
ax[0].set_ylabel('Evidence for that number')
ax[0].set_title(
    f'True: {y[errors[sample2show]].item()}, '
    f'Guessed: {torch.argmax(predictions[errors[sample2show]]).item()}'
)
ax[1].imshow(np.reshape(X[errors[sample2show], :], (28, 28)), cmap='gray')
plt.show()
```

#### ✅ 复习速记

- **公式直觉**：未训练的 10 分类网络输出 `log_softmax` 约为 `ln(0.1) ≈ -2.30`；经 `torch.exp()` 还原后每类概率约 `0.1`。
- **搭档铁律**：`log_softmax + NLLLoss` ≡ `原始 logits + CrossEntropyLoss`，绝不可混用或重复 softmax。
- **调试习惯**：模型训练完不要只盯着单一准确率，务必抽查错误样本及其各类别预测概率分布，洞察模型混淆机理。

---

<a id="l108"></a>
### L108. CodeChallenge: Binarized MNIST images（代码挑战：二值化 MNIST 图像实验）

> 🎬 **课程直达**：[Udemy L108](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844624) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：05:24 ｜ 🏷️ **重要程度**：⭐⭐⭐（实验探究 / 特征表征）

#### 📌 核心内容详解

1. **实验问题提出**
   - 上一节我们将像素值从 `[0, 255]` 连续归一化到了 `[0, 1]`，保留了丰富的中间灰度层级（平滑边缘与细微笔触）。
   - **核心探究**：如果彻底抹除所有中间灰度细节，将图像 **严格二值化（Binarization）**——所有非零像素全部设为 `1.0`，零像素保持 `0.0`（整个数据集只剩 `{0, 1}` 两个唯一值），同样的 FFN 架构与超参数还能维持 `~95%` 的准确率吗？

2. **实现细节与验证**
   - 整个 Notebook 仅改动一行数据预处理代码：
     - 原代码：`dataNorm = data / np.max(data)`
     - 改为：`dataNorm = (data > 0).astype(float)`（先生成布尔掩码 `True/False`，再转为浮点数 `1.0/0.0`，避免直接用布尔类型训练）。
   - **验证技巧**：直方图因为背景 0 太多看不出差别，因此用 `np.unique(dataNorm)` 严格确认数据中仅包含 `[0., 1.]` 两个值（同时送入一个 batch 后再用 `torch.unique(X)` 二次核实）。

3. **实证结果与深度启示**
   - **实验结果**：训练集准确率依然逼近 `100%`，测试集准确率依然稳定在 **~95%**，与保留 256 级连续灰度时几乎毫无差别！
   - **结论**：深度神经网络并不总是需要输入数据中全部精细的数值渐变。对于 MNIST 这类 **几何轮廓（形状拓扑）高度显著** 的任务，中间灰度的抗锯齿边缘属于冗余细节，二值化后的纯粹黑白轮廓已包含足够判别信息。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：**控制变量法（Ablation / Controlled Experiment）** 是深度学习研究的灵魂。本实验完美示范了“仅改动一行代码（连续归一化 → 二值化），其余网络、优化器、学习率、epoch 全部严格锁定”，从而得出无懈可击的因果结论。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：在工程中遇到高维特征或图像任务时，不要盲目假设“越高精度/越多位深（如 float64 或 16-bit 图像）一定越好”，有时适度量化或二值化既省显存又不掉点；但反过来也不可一概而论——对医学影像、自然风景照片等依赖纹理和明暗梯度的任务，粗暴二值化则会毁灭性丢弃信息。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_CodeChallenge_binMNIST.ipynb
import numpy as np
import torch

# 读取 MNIST 数据
data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')
labels = data[:, 0]
data   = data[:, 1:]

# 核心改动：将所有非零像素严格二值化为 1.0，零像素保持 0.0
dataNorm = (data > 0).astype(float)

# 严格验证唯一值：原始为 0~255，二值化后仅剩 [0. 1.]
print('Original unique values count:', len(np.unique(data)))
print('Binarized unique values:', np.unique(dataNorm))

# 转为 Tensor 并构建 DataLoader（其余网络与训练代码与 L107 完全一致）
dataT   = torch.tensor(dataNorm).float()
labelsT = torch.tensor(labels).long()

# 健全性检查：确认进入模型的 batch 严格为二值张量
# X, y = next(iter(train_loader))
# print(torch.unique(X))  # tensor([0., 1.])
```

#### ✅ 复习速记

- 用 `(data > 0).astype(float)` 实现二值化，并用 `np.unique()` / `torch.unique()` 校验，切勿只凭肉眼看直方图。
- 在 MNIST 上，丢弃全部中间灰度仅保留 `{0, 1}` 二值像素，FFN 测试准确率依然保持 `~95%`，说明该任务的核心判别特征是宏观轮廓而非细微灰度过渡。

---

<a id="l109"></a>
### L109. CodeChallenge: Data normalization（代码挑战：训练/测试集归一化尺度不一致的灾难与几何解释）

> 🎬 **课程直达**：[Udemy L109](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844626) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：16:16 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试 / 实验探究）

#### 📌 核心内容详解

1. **Min-Max 归一化回顾与三组对照实验设计**
   - Min-Max 线性缩放公式：`x_norm = (x - min(x)) / (max(x) - min(x))`，保持数据点间的线性相对关系，仅将数值范围压缩到 `[0, 1]`。
   - **关键代码位置变化**：将归一化移到 `train_test_split` **之后**，分别对 `train_data` 和 `test_data` 独立控制，设计 3 组实验（且本节改回模型直接输出 raw logits + `nn.CrossEntropyLoss()`，并同时记录训练/测试双 Loss）：

| 实验编号 | 训练集数值范围 | 测试集数值范围 | 测试集准确率 | 测试集 Loss 表现 | 核心现象 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **实验 0（标准）** | `[0, 1]` | `[0, 1]` | **~95%** | `~0.2`（平稳收敛） | 正常基准表现 |
| **实验 1（仅训归）** | `[0, 1]` | `[0, 255]` | **~95%**（意外还行！） | **~40**（暴涨两个数量级！） | 准确率没崩，但 Loss 数值暴增 200 倍 |
| **实验 2（仅测归）** | `[0, 255]` | `[0, 1]` | **~20%**（彻底崩溃！） | 极高且几乎不下降 | 模型完全失效，略高于随机猜测 |

2. **核心洞见一：Loss 是尺度依赖的，Accuracy 是尺度无关的**
   - **Loss（损失值）是 Scale-Dependent**：其绝对数值直接受输入数据幅值与 logits 大小影响（实验 1 中测试输入放大 255 倍，导致错分样本的交叉熵损失飙升到 `40`，尽管分类对错结果几乎没变）。
   - **如何正确读 Loss 曲线**：不要孤立比较不同量纲下的 Loss 绝对数值，要重点看 **曲线形态（Shape）**：是否稳步下降？是否已趋于平缓（未平缓说明训练轮数不够）？测试 Loss 是否掉头回升（过拟合信号）？
   - **Accuracy（准确率）是布尔量纲无关指标**：天然被约束在 `[0%, 100%]`，适合跨模型、跨数据集横向对比。

3. **核心洞见二：为什么实验 1 没崩、实验 2 却惨败？——高维特征空间的几何直觉**
   - 将 784 维输入空间抽象为三维笛卡尔坐标系，模型学到的各类别判别方向是从原点出发的射线（向量）：

```text
实验 1：小范围训练 [0,1] → 大范围测试 [0,255]      实验 2：大范围训练 [0,255] → 小范围测试 [0,1]
           ↗ 类别A (测试点离得更远！)                         ↗ 类别A (训练点在远处)
         ↗   ●                                              ●
       ↗                                                  ↗
原点 O ──→ 类别B (训练球内射线向外延伸，                 原点 O → ● 类别A/B 缩回原点附近，
       ↘       两向量夹角不变，空间距离反而拉大)              ↘ 判别向量被极度压缩在一起，
         ↘   ●                                                  ●  加上偏置项 b 主导输出 → 彻底混淆！
```

   - **实验 1（训小测大）**：由于 ReLU 具有正齐次性（`ReLU(α x) = α ReLU(x)`，`α > 0`），在 `[0, 1]` 单位球内学好的类别判别方向向外投射到 `[0, 255]` 时，`Wx` 项等比放大约 255 倍（远大于小尺度下学到的偏置 `b`），不同类别的射线反而 **越走越分开**，相对大小关系基本得以维持，因此 `argmax` 分类准确率并未崩塌（但 logits 绝对值放大数百倍，导致交叉熵 Loss 数值爆炸）。
   - **实验 2（训大测小）**：模型在 `[0, 255]` 的极大空间里学到的偏置（Bias）量级与大尺度输入相匹配；面对缩回 `[0, 1]` 原点附近极小范围的测试数据时，`Wx` 项被急剧压缩约 255 倍，输出被原本大尺度下学到的偏置项 `b` 主导，不同类别的输入差异被淹没，导致分类器彻底丧失分辨能力（仅 `~20%`）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**黄金铁律**：
> 1. **永远对输入数据做归一化**（不要因为某些简单数据集如 Qwerties 没归一化也能跑通就心存侥幸，那只是因为原始数据恰好已经落在合适尺度内）。
> 2. **训练集与测试集（及线上推理数据）必须使用完全相同的归一化公式与统计常数！**（工程标准：用训练集算出的 `min/max` 或 `mean/std` 去变换测试集，既保证尺度一致又防止数据泄漏）。

> 🎯 **【高频面试】**：面试官常问：“为什么测试集 Loss 很高但 Accuracy 却很高，或者反过来？” 本节给出了最经典的两种机制之一——**输入缩放/温度系数导致 logits 幅值过大**，让少数错分样本产生极端的交叉熵惩罚，拉高平均 Loss，却不影响 `argmax` 的准确率。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：线上部署模型时最隐蔽的线上事故之一就是 **训练/推理预处理不一致**（例如训练时用 `ToTensor()` 把像素除 255 变成 `[0, 1]`，而 C++/Python 推理服务直接把 OpenCV 读出的 `[0, 255]` 矩阵喂了进去）。务必写断言或打印 `min/max` 范围来实证核对！

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_CodeChallenge_normalization.ipynb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')
labels = data[:, 0]
data   = data[:, 1:]

# Step 1 & 2: 先转 Tensor 并划分，再分别控制训练/测试集归一化
dataT   = torch.tensor(data).float()
labelsT = torch.tensor(labels).long()
train_data, test_data, train_labels, test_labels = train_test_split(
    dataT, labelsT, test_size=.1
)

# 通过注释以下两行之一，即可复现全部 3 组对照实验：
# 实验 0: 两行都保留；实验 1: 注释 test_data 行；实验 2: 注释 train_data 行
train_data = train_data / torch.max(train_data)
# 注意：此处因 MNIST 训练/测试集像素上限恰好均为 255 才等价；
# 严格工程规范应复用训练集统计量（如 train_max = torch.max(train_data); test_data = test_data / train_max）以防数据泄漏与尺度漂移！
test_data  = test_data  / torch.max(test_data)

train_loader = DataLoader(TensorDataset(train_data, train_labels),
                          batch_size=32, shuffle=True, drop_last=True)
test_loader  = DataLoader(TensorDataset(test_data, test_labels),
                          batch_size=len(test_labels))

# 实证打印：确认训练集与测试集的实际数值范围
print('Training data range %g to %g' % (
    torch.min(train_loader.dataset.tensors[0]),
    torch.max(train_loader.dataset.tensors[0])
))
print('Test data range %g to %g' % (
    torch.min(test_loader.dataset.tensors[0]),
    torch.max(test_loader.dataset.tensors[0])
))

# 本节改用标准搭配：模型输出 raw logits + nn.CrossEntropyLoss()
def createTheMNISTNet():
    class mnistNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input  = nn.Linear(784, 64)
            self.fc1    = nn.Linear(64, 32)
            self.fc2    = nn.Linear(32, 32)
            self.output = nn.Linear(32, 10)

        def forward(self, x):
            x = F.relu(self.input(x))
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.output(x)  # 直接输出 logits

    net       = mnistNet()
    lossfun   = nn.CrossEntropyLoss()  # 内部自动计算 log_softmax + NLLLoss
    optimizer = torch.optim.SGD(net.parameters(), lr=.01)
    return net, lossfun, optimizer

# 训练循环中同时记录 train loss (losses[:, 0]) 与 test loss (losses[:, 1])
# losses = torch.zeros((numepochs, 2))
# 测试阶段：
# with torch.no_grad():
#     yHat = net(X)
# testAcc.append(100 * torch.mean((torch.argmax(yHat, axis=1) == y).float()))
# losses[epochi, 1] = lossfun(yHat, y).item()
```

#### ✅ 复习速记

- **实验记忆**：训 `[0,1]` 测 `[0,255]` → 准确率仍 `~95%` 但测试 Loss 暴涨至 `~40`；训 `[0,255]` 测 `[0,1]` → 准确率暴跌至 `~20%` 彻底失效。
- **核心原则**：Loss 看趋势形态（受尺度影响），Accuracy 看绝对数值；训练与推理必须严格共享同一套归一化尺度。

---

<a id="l110"></a>
### L110. Distributions of weights pre- and post-learning（训练前后权重分布的动态演化）

> 🎬 **课程直达**：[Udemy L110](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844628) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：14:48 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（内部机理 / PyTorch调试）

#### 📌 核心内容详解

1. **深度学习训练的本质：权重分布的塑形**
   - 训练神经网络的数学目标，就是寻找一组可训练参数（权重与偏置）`W* = argmin_W L(f_W(X), y)`，使预测输出与真实标签的误差最小化。
   - 本节作为后续“权重初始化专题”的前瞻，带你打开黑盒，直接提取并可视化网络内部权重矩阵在 **初始化时刻** 与 **100 个 epoch 训练全过程** 中的统计分布变化。

2. **如何解剖 PyTorch 模型的内部层权重？**
   - 所谓“输入层”、“隐藏层”，在底层本质上只是普通二维矩阵（如 `net.input.weight` 形状为 `[64, 784]`，`net.fc1.weight` 形状为 `[32, 64]`）。
   - **PyTorch 默认初始化的秘密**：
     - 提取 `net.input.weight.detach().flatten()` 绘制直方图会发现：PyTorch 对 `nn.Linear` 的默认权重初始化是 **关于 0 对称的均匀分布（Uniform Distribution）**，而非高斯分布！
     - 且不同层的初始化范围 **并不相同**！输入层（入度 `in_features=784`）的权重范围很窄（约 `[-0.0357, +0.0357]`），而 `fc1`（入度 `64`）的范围明显更宽（约 `[-0.125, +0.125]`）。这是因为 PyTorch 的 `nn.Linear` 默认调用 `kaiming_uniform_(weight, a=√5)`，其界限恰好化简为精确的 `[-1 / √in_features, +1 / √in_features]`（`1 / √784 ≈ 0.0357`，`1 / √64 = 0.125`；注意这不同于标准 ReLU Kaiming 均匀初始化 `a=0` 时的界限 `±√(6 / in_features)`、方差 `2 / in_features`）。

3. **训练过程中权重分布的动态演化（100 Epochs）**
   - Mike 编写了 `weightsHistogram(net)` 函数，在每个 epoch 开始前将全网所有层的参数拼接为一维向量 `W`，使用 **固定区间与分箱**（`np.linspace(-0.8, 0.8, 101)`，`density=True`）计算概率密度直方图，并用两种方式可视化：
     - **叠加折线图（橙色 → 蓝色渐变）**：起始的橙色曲线呈陡峭窄幅的均匀分布峰；随着训练推进（趋向蓝色），中心峰值不断压低、展宽，两侧拖出对称的长尾，**从均匀分布逐渐演化为近似高斯分布（正态分布）**！
     - **二维热力图（Epoch × Weight Value）**：纵轴为 epoch，横轴为权重值，颜色代表密度——呈现出一道从底部窄亮柱向上逐渐扩散的“沙漠星空光束”形状。
   - **背后机理**：训练让网络识别出哪些特征连接更关键、哪些连接无关紧要——重要节点的权重向更大的正值或负值漂移，不重要节点的权重留在零附近，从而在更大的数值跨度上形成层次分明的权重分化。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：记住 PyTorch 提取参数做统计/可视化的标准链式调用：
> `layer.detach().cpu().flatten().numpy()` —— 其中 `.detach()` 负责将张量从 Autograd 计算图中剥离，避免触发梯度追踪报错或占用显存；`.cpu()` 确保当模型位于 GPU 时也能安全转为 NumPy 数组（CPU 环境下调用无额外开销）。

> 💡 **【科研与工程思维】**：跨 epoch 对比直方图时，**必须硬编码统一的 `bins` 边界**（如 `np.linspace(-0.8, 0.8, 101)`），否则每个 epoch 自动计算的横轴刻度不同，既无法画热力图，也无法直观对比分布的展宽趋势。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：`nn.Linear(in_features, out_features)` 的权重矩阵 `.weight.shape` 是 `(out_features, in_features)`（即 `[64, 784]` 而非 `[784, 64]`），因为前向计算执行的是 `y = x Wᵀ + b`。此外，遍历 `net.parameters()` 会同时包含 `weight` 和 `bias`；若只想统计纯权重，应遍历 `net.named_parameters()` 并过滤 `'weight' in name`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_weightHistograms.ipynb
import numpy as np
import torch
import matplotlib.pyplot as plt

# 1. 探索单个层的权重属性与初始分布
# net = createTheMNISTNet()[0]
# print(net.input.weight.shape)  # torch.Size([64, 784])
# w = net.input.weight.detach().flatten()
# plt.hist(w, 40)

# 2. 提取全网参数并计算固定分箱的概率密度直方图
def weightsHistogram(net):
    W = np.array([])
    # 拼接网络中所有层的参数（weight + bias）
    for layer in net.parameters():
        W = np.concatenate((W, layer.detach().flatten().numpy()))

    # 必须硬编码固定 bins，确保各 epoch 的 x 轴完全对齐
    histy, histx = np.histogram(W, bins=np.linspace(-.8, .8, 101), density=True)
    histx = (histx[1:] + histx[:-1]) / 2  # 计算每个 bin 的中心点
    return histx, histy

# 3. 在训练循环（100 epochs）中记录每个 epoch 的权重分布
# histy = np.zeros((numepochs, 100))
# for epochi in range(numepochs):
#     histx, histy[epochi, :] = weightsHistogram(net)
#     ... (标准 mini-batch 训练与测试评估) ...

# 4. 可视化权重分布随训练演化的两种视图
def plotWeightEvolution(histx, histy):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))

    # 左图：叠加密度曲线（颜色从橙色 epoch 0 渐变到蓝色 epoch 99）
    for i in range(histy.shape[0]):
        ax[0].plot(histx, histy[i, :], color=[1 - i/100, .3, i/100])
    ax[0].set_title('Histograms of weights')
    ax[0].set_xlabel('Weight value')
    ax[0].set_ylabel('Density')

    # 右图：二维热力图（纵轴为 epoch，横轴为权重值）
    ax[1].imshow(histy, vmin=0, vmax=3,
                 extent=[histx[0], histx[-1], 0, histy.shape[0]],
                 aspect='auto', origin='lower')
    ax[1].set_xlabel('Weight value')
    ax[1].set_ylabel('Training epoch')
    plt.show()
```

#### ✅ 复习速记

- PyTorch `nn.Linear` 默认权重初始化为关于 0 对称的 **均匀分布**，范围随 `1 / √in_features` 缩放；训练过程中，权重向正负两端扩散，整体逐渐演化为 **近似高斯分布**。
- 可视化或导出 PyTorch 参数张量时，务必使用 `.detach().cpu().flatten().numpy()` 脱离计算图并兼容 GPU 设备。

---

<a id="l111"></a>
### L111. CodeChallenge: MNIST and breadth vs. depth（代码挑战：MNIST 上的网络宽度 vs. 深度扫描实验）

> 🎬 **课程直达**：[Udemy L111](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844630) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：12:35 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（实验探究 / 动态架构 / 高频面试）

#### 📌 核心内容详解

1. **实验设计与动态网络构建（`nn.ModuleDict`）**
   - **概念回顾**：**深度（Depth）** 指隐藏层的层数（`nLayers`）；**宽度（Breadth / Width）** 指每层隐藏层的神经元数量（`nUnits`）。
   - **参数网格扫描（Grid Search）**：
     - 隐藏层数 `numlayers = range(1, 4)` → `{1, 2, 3}` 层；
     - 每层节点数 `numunits = np.arange(50, 251, 50)` → `{50, 100, 150, 200, 250}`（注意上限写 `251` 因为 `np.arange` 左闭右开）；
     - 共训练 `3 × 5 = 15` 个独立模型，每个模型训练 60 epochs，取最后 5 个 epoch 的均值作为该配置的最终训练/测试准确率。
   - **PyTorch 动态层管理**：使用 `self.layers = nn.ModuleDict()` 配合 `for` 循环动态创建 `hidden0, hidden1, ...`，在 `forward` 中同步循环前向传播。

2. **震撼对比：MNIST 实验结论 vs. 早期 Iris（鸢尾花）实验结论完全相反！**

| 对比维度 | Iris 数据集（低维简单任务：4 特征 / 3 类别） | MNIST 数据集（高维复杂任务：784 特征 / 10 类别） |
| :--- | :--- | :--- |
| **增加宽度（Units）** | 约 `50~80` 个节点即达饱和上限 | 从 `50` 增至 `250` 准确率持续攀升，甚至尚未见顶 |
| **增加深度（Layers）** | **1 层最优**，加深反而变差、徒增训练耗时 | **层数越深越好（3 层 > 2 层 > 1 层）**，测试集持续逼近更高精度 |

3. **核心规律与科学家思维**
   - **为什么同一套实验在两个数据集上得出截然相反的结论？**
     - **核心原理**：**越复杂、越高维、映射越抽象的问题，越受益于更深、更宽的网络**。深层网络能通过多层非线性组合高效构建抽象表征；而像 Iris 这样仅 4 个特征的简单任务，加深网络属于“杀鸡用牛刀”，不仅冗余、难优化，还增加过拟合风险与算力开销。
   - **深度学习没有放之四海而皆准的万能法则**：单一数据集上的超参数结论 **不可盲目外推** 到其他任务。深度学习工程师必须像 **实验科学家（Experimental Scientist）** 一样，针对具体问题设计对照实验、用数据说话。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：用 Python 容器批量管理动态网络层时，**必须使用 `nn.ModuleDict()` 或 `nn.ModuleList()`**，严禁使用普通的 Python `dict` 或 `list`！否则 PyTorch 无法自动注册这些层的参数，`net.parameters()` 会漏掉它们，导致权重永远不更新！

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **推理阶段务必关闭梯度追踪**：在长达 20~30 分钟的网格扫描实验中，评估测试集时使用 `net.eval()` 配合 `with torch.inference_mode():`（PyTorch 2.x 推荐，比 `torch.no_grad()` 更高效）能显著节省内存与计算时间。
> 2. **长耗时实验加进度日志**：Mike 平时崇尚极简输出，但对于运行半小时的网格搜索，强烈建议每完成一组实验打印进度（如 `Finished units 3/5 and layers 2/3`），方便监控避免“假死焦虑”。
> 3. **隐藏层计数口径提示**：下方课堂代码中 `self.layers['input']` 后已接 `F.relu`，因此它本身构成第 1 个隐藏激活层，循环里的 `nLayers` 实际控制的是 **额外堆叠的等宽隐藏层数**（总隐藏激活层数为 `nLayers + 1`），阅读或对比论文架构时注意区分。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_CodeChallengeBreadthDepth.ipynb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 1. 使用 nn.ModuleDict 构建可变深度、可变宽度的动态 FFN
def createTheMNISTNet(nUnits, nLayers):
    class mnistNet(nn.Module):
        def __init__(self, nUnits, nLayers):
            super().__init__()
            self.layers  = nn.ModuleDict()
            self.nLayers = nLayers

            # 输入层：784 -> nUnits
            self.layers['input'] = nn.Linear(784, nUnits)
            # 动态堆叠 nLayers 个等宽隐藏层
            for i in range(nLayers):
                self.layers[f'hidden{i}'] = nn.Linear(nUnits, nUnits)
            # 输出层：nUnits -> 10
            self.layers['output'] = nn.Linear(nUnits, 10)

        def forward(self, x):
            x = F.relu(self.layers['input'](x))
            for i in range(self.nLayers):
                x = F.relu(self.layers[f'hidden{i}'](x))
            return self.layers['output'](x)  # raw logits

    net       = mnistNet(nUnits, nLayers)
    lossfun   = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=.01)
    return net, lossfun, optimizer

# 2. 双重循环网格扫描：深度 (1~3) × 宽度 (50~250 步长 50)
numlayers  = range(1, 4)            # [1, 2, 3]
numunits   = np.arange(50, 251, 50) # [50, 100, 150, 200, 250]
accuracies = np.zeros((2, len(numunits), len(numlayers)))  # [Train/Test, units, layers]

for unitidx in range(len(numunits)):
    for layeridx in range(len(numlayers)):
        # 每次创建全新随机初始化的模型并训练 60 epochs
        trainAcc, testAcc, losses, net = function2trainTheModel(
            numunits[unitidx], numlayers[layeridx]
        )
        # 记录最后 5 个 epoch 的平均准确率，降低单步波动噪声
        accuracies[0, unitidx, layeridx] = np.mean(trainAcc[-5:])
        accuracies[1, unitidx, layeridx] = np.mean(testAcc[-5:])
        print(f'Finished units {unitidx+1}/{len(numunits)} and layers {layeridx+1}/{len(numlayers)}')

# 3. 绘制训练/测试准确率随宽度与深度变化的曲线
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
ax[0].plot(numunits, accuracies[0, :, :], 'o-', markerfacecolor='w', markersize=9)
ax[1].plot(numunits, accuracies[1, :, :], 'o-', markerfacecolor='w', markersize=9)
for i in range(2):
    ax[i].legend(numlayers, title='Hidden layers')
    ax[i].set_ylabel('Accuracy (%)')
    ax[i].set_xlabel('Number of hidden units')
    ax[i].set_title('Train' if i == 0 else 'Test')
plt.show()
```

#### ✅ 复习速记

- 动态层数网络用 `nn.ModuleDict` / `nn.ModuleList` 注册，绝不能用普通 Python `dict/list`。
- **任务复杂度决定网络容量需求**：高维复杂任务（MNIST）随深度和宽度增加性能显著提升；低维简单任务（Iris）过深反而退化。

---

<a id="l112"></a>
### L112. CodeChallenge: Optimizers and MNIST（代码挑战：优化器 × 学习率对数扫描实验）

> 🎬 **课程直达**：[Udemy L112](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844632) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：07:06 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试 / 实验探究）

#### 📌 核心内容详解

1. **实验设置与反射动态加载优化器**
   - **实验矩阵（3 × 6 = 18 组模型）**：
     - 3 种主流优化器：`['SGD', 'RMSprop', 'Adam']`；
     - 6 个 **对数等距（Log-spaced）** 学习率：从 `0.0001`（`10⁻⁴`）到 `0.1`（`10⁻¹`），使用 `np.logspace(np.log10(.0001), np.log10(.1), 6)`；
     - 固定网络架构 `784 → 64 → 32 → 32 → 10`，训练 `100 epochs`，以最后 `10` 个 epoch 的平均测试准确率作为性能指标。
   - **Python 工程技巧（软编码优化器）**：通过 `optifun = getattr(torch.optim, optimizerAlgo)` 将字符串 `'Adam'` / `'SGD'` / `'RMSprop'` 动态映射为 `torch.optim` 下的优化器类，代码整洁且易于自动化扫参。

2. **实证结果：经典的“镜像互补曲线”**

```text
测试准确率 (%)
100% ┤     ●━━━━━●━━━━━●               ← RMSprop / Adam：小学习率 (1e-4 ~ 1e-2) 极强，
     │                 ╲   ●━━━━━●       lr 过大 (0.1) 时剧烈震荡崩塌！
 50% ┤                  ╲ ╱
     │                   ╳
 10% ┤  ●━━━━━●         ╱ ╲            ← SGD：小学习率步子太小几乎走不动（100 epoch 学不出来），
     └──┴─────┴─────┴──┴───┴──────→      需要较大 lr (0.01 ~ 0.1) 才能高效收敛！
       1e-4  4e-4  1.6e-3 6.3e-3 2.5e-2 1e-1  (Learning Rate, 对数坐标)
```

3. **深层原理解读**
   - **为什么 Adam / RMSprop 偏爱较小初始学习率（如 `10⁻³`、`10⁻⁴`）？**
     - 这两种自适应优化器内部追踪梯度的一阶矩/二阶矩（历史梯度方差），能够 **动态缩放每个参数的有效学习率**。初始 `lr` 设得较小时，它们会自动放大平缓方向的步长并快速收敛；而初始 `lr` 设得过大（如 `0.1`）时，自适应缩放叠加过大的基础步长会导致参数剧烈发散震荡，准确率断崖下跌。
   - **为什么基础 SGD 在小学习率下几乎“纹丝不动”？**
     - SGD 没有自适应步长放大机制，当 `lr = 0.0001` 时，每次更新步长极微小（类比梯度消失效应），在有限的 100 个 epoch 内根本无法走出初始随机区域（也许给 10,000 个 epoch 能学会，但完全不现实）；只有把 `lr` 提高到 `0.01 ~ 0.1`，SGD 才能达到与 Adam 媲美的 `~95%+` 精度。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🎯 **【高频面试】**：**不同优化器的默认学习率经验值**：
> - `Adam` / `AdamW` / `RMSprop`：首选 **`1e-3`（0.001）** 或 **`3e-4`** 起步，切忌直接给 `0.1`！
> - `SGD`（无动量或带动量）：通常需要比 Adam **大 10~100 倍** 的学习率（如 **`0.01` ~ `0.1`**）。
> - **PyTorch 2.x 工程选型提示**：若需要配合权重衰减（Weight Decay）防过拟合，现代实战应优先选用 **`torch.optim.AdamW`**（解耦权重衰减），而非 `Adam(weight_decay=...)`（后者将 L2 惩罚混入自适应二阶矩缩放，导致衰减力度失真）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：学习率扫描（Learning Rate Sweep）**必须使用对数尺度**（`np.logspace`）而非线性尺度（`np.linspace`）！因为学习率对训练动力学的影响是按 **数量级** 变化的（`0.0001 → 0.001 → 0.01 → 0.1`），线性采样会把绝大多数算力浪费在 `[0.05, 0.1]` 这一狭窄高值区间。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_CodeChallenge_optimizers.ipynb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 1. 支持软编码优化器与学习率的模型工厂函数
def createTheMNISTNet(optimizerAlgo, learningrate):
    class mnistNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input  = nn.Linear(784, 64)
            self.fc1    = nn.Linear(64, 32)
            self.fc2    = nn.Linear(32, 32)
            self.output = nn.Linear(32, 10)

        def forward(self, x):
            x = F.relu(self.input(x))
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.output(x)

    net     = mnistNet()
    lossfun = nn.CrossEntropyLoss()

    # 关键技巧：通过 getattr 动态获取 torch.optim 下的优化器类
    optifun   = getattr(torch.optim, optimizerAlgo)
    optimizer = optifun(net.parameters(), lr=learningrate)
    return net, lossfun, optimizer

# 2. 对数尺度扫描 6 个学习率 × 3 种优化器（每个模型训练 100 epochs）
learningRates = np.logspace(np.log10(.0001), np.log10(.1), 6)
optimTypes    = ['SGD', 'RMSprop', 'Adam']

finalPerformance = np.zeros((len(learningRates), len(optimTypes)))

for idx_o, opto in enumerate(optimTypes):
    for idx_l, lr in enumerate(learningRates):
        trainAcc, testAcc, losses, net = function2trainTheModel(opto, lr)
        # 取最后 10 个 epoch 的平均测试准确率
        finalPerformance[idx_l, idx_o] = np.mean(testAcc[-10:])

# 3. 绘制对数横轴对比图
plt.plot(learningRates, finalPerformance, 'o-', linewidth=2)
plt.legend(optimTypes)
plt.xscale('log')
plt.xlabel('Learning rates')
plt.ylabel('Test accuracy (ave. last 10 epochs)')
plt.title('Comparison of optimizers by learning rate')
plt.show()
```

#### ✅ 复习速记

- 用 `getattr(torch.optim, optimizerAlgo)` 动态实例化优化器，用 `np.logspace()` 做对数学习率扫描。
- **黄金经验**：`Adam / RMSprop` 配小学习率（`1e-4 ~ 1e-2`），`SGD` 配较大学习率（`1e-2 ~ 1e-1`）；反之则要么震荡崩溃、要么停滞不前。

---

<a id="l113"></a>
### L113. Scrambled MNIST（像素打乱的 MNIST 实验：揭示 FFN 空间盲区）

> 🎬 **课程直达**：[Udemy L113](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844634) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：08:00 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 架构转折点 / 高频面试）

#### 📌 核心内容详解

1. **实验构想：把数字彻底“炒成散蛋（Scrambled Eggs）”**
   - 使用 `eggs = np.random.permutation(784)` 生成一个随机列置换索引，对数据集中的 **所有图像应用同一套随机像素重排**：`scrambled = dataNorm[:, eggs]`。
   - 重排后还原成 `28 × 28` 图像，在人类眼中彻底沦为毫无意义的 **随机雪花噪点**，完全看不出任何数字形状。
   - **灵魂拷问**：把这批“人类彻底认不出的雪花噪点”送进之前的标准 FFN 训练和测试，准确率会掉到多少？

2. **反直觉的实证结果与底层数学真相**
   - **实验结果**：FFN 的测试集准确率竟然高达 **~96%**——与未打乱的原始清晰 MNIST 图像 **毫无差别**（甚至略高一点点）！
   - **为什么会这样？（核心本质）**：
     - FFN 根本 **不接收二维图像**，它接收的只是一个 784 维的扁平特征向量 `[x₁, x₂, ..., x₇₈₄]`。
     - 输入层的全连接权重矩阵 `W ∈ ℝ⁶⁴ˣ⁷⁸⁴` 对 784 个输入特征 **完全一视同仁（置换不变性 / Permutation Invariance）**：只要所有样本（训练+测试）共享同一套列置换矩阵 `P`（正交矩阵，满足 `P Pᵀ = I`），打乱后的输入 `x' = x P` 等价于把 `W` 的列同步置换为 `W' = W P`，全连接层的点积计算 `(x P)(W P)ᵀ = x P Pᵀ Wᵀ = x Wᵀ` 在数学上 **完全等价**！
     - FFN 从始至终都不知道“像素 100 和像素 101 是空间相邻的”，它只是在学习“某些编号的特征同时激活时对应数字几”。

```text
原始图像向量 x = [x₀, x₁, x₂, ..., x₇₈₃]  ──(固定列置换 P)──>  打乱向量 x' = xP
                                                                    │
人类视觉（依赖二维局部邻域结构）：彻底崩溃，只见随机噪点                 │
FFN 输入层（全连接无视坐标顺序）：等价于权重列同步重排 W' = WP，学习能力 100% 无损！
CNN 卷积层（依赖局部空间相关性）：局部 3×3 窗口语义被彻底摧毁，性能必然暴跌！
```

3. **通向 CNN（卷积神经网络）的伏笔**
   - 这个实验一针见血地指出了 FFN 处理图像的本质特点：**FFN 完全不利用图像中的空间拓扑结构与局部空间自相关性（Spatial Autocorrelation）**。
   - 这也是为什么后续必须引入 **CNN**——CNN 通过局部卷积核与权重共享，专门利用像素的二维邻域结构，在大幅减少参数量的同时提取局部边缘、纹理与部件特征。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**区分两个容易混淆的概念**：
> - **所有图像使用同一套置换**（本节实验）：特征列顺序虽被打乱，但跨样本的特征语义依然一一对齐，FFN 性能 **完全不受影响（~96%）**。
> - **每张图像各自使用不同的随机置换**（Notebook 课后思考题）：每张图的第 `k` 列对应完全不同的空间像素，样本间特征彻底失去对应关系，FFN 将 **彻底无法学习（准确率暴跌至 ~10% 随机水平）**。

> 🎯 **【高频面试】**：面试官常问：“如果把 MNIST 每张图的像素用同一个固定随机排列打乱，MLP（FFN）和 CNN 的表现分别会怎样？”
> - **标准高分答法**：MLP 性能 **几乎不变**（全连接层对输入特征顺序具有置换对称性，不利用空间邻域）；CNN 性能 **大幅下降**（局部卷积核强依赖相邻像素的空间相关性，打乱后局部纹理与边缘结构被彻底破坏）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_scrambledMNIST.ipynb
import numpy as np
import torch
import matplotlib.pyplot as plt

# 1. 加载并归一化数据
data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')
labels   = data[:, 0]
data     = data[:, 1:]
dataNorm = data / np.max(data)

# 2. 核心实验操作：生成一套全局随机列置换，应用于全部 20,000 张图像
eggs = np.random.permutation(data.shape[1])  # 0~783 的随机排列
scrambled = dataNorm[:, eggs]                # 仅重排列，行（样本）不变

# 可视化打乱后的图像（人类完全无法识别）
fig, axs = plt.subplots(3, 4, figsize=(10, 6))
for ax in axs.flatten():
    randimg2show = np.random.randint(0, high=data.shape[0])
    img = np.reshape(scrambled[randimg2show, :], (28, 28))
    ax.imshow(img, cmap='gray')
    ax.set_title('The number %i' % labels[randimg2show])
plt.suptitle('The scrambled data', fontsize=20)
plt.tight_layout(rect=[0, 0, 1, .95])
plt.show()

# 3. 将 scrambled 喂入与之前完全相同的 FFN (784->64->32->32->10) + CrossEntropyLoss + SGD(0.01)
# 训练 100 epochs 后，测试集准确率依然达到 ~96%！
```

#### ✅ 复习速记

- 用 `np.random.permutation(784)` 对所有样本做统一列打乱后，FFN 依然能达到 `~96%` 测试准确率。
- **核心结论**：FFN 根本不感知图像的二维空间位置关系，它仅对固定索引位置的特征组合建模——这正是它不适合复杂视觉任务的根源。

---

<a id="l114"></a>
### L114. Shifted MNIST（平移 MNIST 实验：暴露 FFN 缺乏平移不变性的致命短板）

> 🎬 **课程直达**：[Udemy L114](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844636) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：11:25 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 架构转折点 / 高频面试）

#### 📌 核心内容详解

1. **实验构想：如果测试图像仅仅左右平移了几个像素呢？**
   - 上一节证明了“训练和测试一起打乱（或一起固定平移）”对 FFN 毫无影响。
   - **更贴近真实世界的场景**：训练集中的数字都在正中央，但测试集中的每张数字各自随机向左或向右平移了 `-10` 到 `+10` 个像素（PyTorch 中使用循环移位函数 `torch.roll(img, shifts, dims=1)` 实现水平滚动）。
   - 对人类而言，数字 “9” 往右挪了 8 个像素，依然一眼就能认出是 “9”；但 FFN 会怎么表现？

2. **深入解剖 PyTorch `DataLoader` 对象结构**
   - Mike 在本节首次拆解 `DataLoader` 的内部属性链，方便直接原地修改数据集张量：
     - `test_loader` → `.dataset`（`TensorDataset` 对象）→ `.tensors`（包含 `(图像特征矩阵, 标签向量)` 的二元组）→ `test_loader.dataset.tensors[0][i, :]`（取出第 `i` 张图像的 784 维向量）。
   - 平移单张图像的三步标准操作：
     1. 还原 2D：`img.reshape(28, 28)`；
     2. 水平循环移位：`torch.roll(..., randroll, dims=1)`（`dims=1` 为列方向即左右平移；`dims=0` 为行方向即上下平移）；
     3. 重新展平写回：课堂原版写为 `img.reshape(1, -1)`（但在 PyTorch 2.x 中须改为 `img.reshape(-1)` 或 `img.flatten()` 以严格匹配左侧 1D 切片 `[784]`）。

3. **惨烈的实证结果与深度反思**
   - **实验结果**：训练集准确率依然接近 `100%`（说明代码与训练流程完全正常），但 **测试集准确率断崖式暴跌至 ~33%！**（虽略高于 `10%` 的随机水平，但已彻底丧失实用价值）。
   - **为什么“彻底打乱所有像素”还能考 96%，而“仅仅左右平移几个像素”却只考 33%？**
     - **核心原因**：FFN 学到的是 **与绝对像素坐标（列索引）强绑定的权重模板**！
     - 在 Scrambled MNIST 中，虽然位置乱了，但训练和测试的“乱法完全一致”，像素列索引依然对齐；而在 Shifted MNIST 中，测试图片里“数字 9 的圆圈”从原来的第 `k` 列跑到了第 `k+8` 列，原本负责识别该圆圈的神经元权重全扑了空！
     - **致命短板**：**FFN 不具备平移不变性（Translation Invariance）**。注意这并非 FFN 本身“一无是处”（它在表格数据、特征向量任务上极其强大），而是 **FFN 用于图像处理的固有结构性局限**——这为下一大阶段引出 **CNN（通过卷积核滑动扫描 + 池化天然获得平移等变性与不变性）** 奠定了最坚实的动机！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：把 **L113（Scrambled MNIST）** 和 **L114（Shifted MNIST）** 放在一起对比记忆，就彻底理解了“为什么图像任务必须用 CNN 而不是 FFN”：
> - **L113**：FFN 无视空间邻域结构（全连接参数冗余巨大）；
> - **L114**：FFN 缺乏平移不变性（物体稍微偏离中心即识别崩溃）。

> 💡 **【科研与工程思维】**：Mike 强调：**运行实验前，一定要先提出假设（Hypothesis）！** 哪怕预测错了也毫无关系——带着预期看结果，大脑才会产生“认知惊奇（Surprise）”，从而真正内化底层原理，而不是麻木地被动接受屏幕输出。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：`torch.roll(tensor, shifts, dims)` 执行的是 **循环移位（Wrap-around）**——移出右边界的像素会从左边界绕回来。由于 MNIST 边缘大多是黑色背景（0），小幅度 roll 问题不大，但平移幅度过大时数字笔画会断裂绕到另一侧；在真实图像增强任务中通常使用 `torchvision.transforms.RandomAffine` 配合零填充（Zero-padding）来避免绕回伪影。

> ⚠️ **【PyTorch 2.x / 现代规范提示】**：下方课堂原版代码中的 `test_loader.dataset.tensors[0][i, :] = img.reshape(1, -1)` 将 2D 张量 `[1, 784]` 赋值给 1D 切片 `[784]`，在 **PyTorch 2.x 中会直接抛出 `RuntimeError`（维度不匹配无法广播）**！实际运行时请改为 `img.reshape(-1)` 或 `img.flatten()`，使其与左侧 `[784]` 严格同阶。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_shiftedMNIST.ipynb
import numpy as np
import torch
import matplotlib.pyplot as plt

# 1. 演示如何访问 DataLoader 内部张量并用 torch.roll 水平平移单张图像
tmp = test_loader.dataset.tensors[0][0, :]   # 取出测试集第 0 张图 [784]
tmp = tmp.reshape(28, 28)                    # 还原为 2D 图像 [28, 28]

# dims=1 表示沿列方向（水平）滚动，正数向右移 8 像素，负数向左移
tmpS = torch.roll(tmp, shifts=8, dims=1)

# 2. 对测试集中的每一张图像施加 [-10, +10] 像素的随机水平平移
# 注意：训练集保持原始居中状态不变！
for i in range(test_loader.dataset.tensors[0].shape[0]):
    img = test_loader.dataset.tensors[0][i, :]          # [784]
    randroll = np.random.randint(-10, 11)               # [-10, 10] 随机整数
    img = torch.roll(img.reshape(28, 28), randroll, dims=1)
    # 重新展平并原地写回 test_loader（⚠️ PyTorch 2.x 会因 [1, 784] vs [784] 报 RuntimeError，请改为 img.reshape(-1) 或 img.flatten()）
    test_loader.dataset.tensors[0][i, :] = img.reshape(1, -1)

# 3. 使用标准 FFN (784->64->32->32->10) + CrossEntropyLoss + SGD(0.01) 训练 50 epochs
# 结果：训练准确率 ~99%，但平移后的测试集准确率暴跌至 ~33%！
```

#### ✅ 复习速记

- 通过 `loader.dataset.tensors[0]` 可直接访问 `TensorDataset` 内部特征张量；`torch.roll(img, shifts, dims=1)` 实现水平循环移位（`dims=0` 为垂直）。
- **核心结论**：训练集居中、测试集随机平移 `±10` 像素时，FFN 测试准确率从 `95%` 暴跌至 `~33%`，暴露了 FFN 缺乏 **平移不变性（Translation Invariance）** 的图像短板，直接引出 CNN。

---

<a id="l115"></a>
### L115. CodeChallenge: The mystery of the missing 7（代码挑战：消失的数字 7——分布外 OOD 样本行为探究）

> 🎬 **课程直达**：[Udemy L115](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844646) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：10:47 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（实验探究 / 模型可解释性 / OOD 认知）

#### 📌 核心内容详解

1. **实验构想：把神经网络推出舒适区（Out-of-Distribution, OOD 测试）**
   - 如果一个 10 分类网络在训练时 **从未见过数字 “7”**（仅用 `0, 1, 2, 3, 4, 5, 6, 8, 9` 共 9 类数据训练，输出层仍保留 10 个节点，但第 7 号输出节点从未收到正样本监督），训练完成后把全部数字 “7” 作为测试集喂给它，它会如何反应？
   - **数据切分实现**：
     - 仍然先对全体 20,000 张图统一归一化到 `[0, 1]`；
     - 构建布尔掩码 `where7 = (labels == 7)`；
     - 训练集：`dataNo7 = dataT[~where7, :]`，`labelsNo7 = labelsT[~where7]`（用 `np.unique(labelsNo7)` 验证不含 7）；
     - 测试集：`data7 = dataT[where7, :]`（仅需特征张量，无需标签，构建单元素 `TensorDataset(data7)`，取出时用 `X = next(iter(test_loader))[0]`）。

2. **实证结果与行为解剖**
   - **训练阶段**：模型在其余 9 个数字上完美拟合，100 epochs 后训练准确率高达 **99.99%**。
   - **面对从未见过的 “7” 时的预测分布**：
     - 模型 **几乎绝对不会（0%）** 把 “7” 预测为 “7”——不仅因为输出节点 7 从未见过正样本，更因为 Softmax 交叉熵损失对每个非 7 训练样本都会产生正梯度 `∂L / ∂z₇ = p₇ > 0`，梯度下降在每个 batch 都会 **持续把第 7 号 logit 压向极小负值（趋近 `-∞`）**；
     - **超过 60% 的 “7” 被归类为 “9”**，其次是 **“2”、“1”、“3”、“4”** 等；
     - 逐张检查错判原图会发现极具人类直觉的规律：顶部圆润的 “7” 被判为 “9”，笔直的 “7” 被判为 “1”，带折角或横杠的 “7” 被判为 “4” 或 “2”。
   - **查看单样本的 Softmax 概率证据（`torch.exp(predictions[sample2show])`）**：
     - 某些 “7” 会让模型产生犹豫（比如给 “9” 较高概率，同时给 “2” 和 “3” 分配可观概率）；
     - 而更值得警惕的是：**对某些 “7”，模型竟然能以 85%~90% 的极高置信度笃定它是 “2” 或 “9”！**

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**深度学习安全与 OOD（Out-of-Distribution，分布外）过度自信隐患！**
> 传统闭集（Closed-set）分类网络受限于 Softmax 归一化约束（所有已知类别概率之和强制等于 `1`），它 **没有“我不知道 / 这是新类别”的拒识选项**。面对从未见过的未知类别，模型不仅必然错分，还常常表现出 **极其危险的高置信度误判**（例如自动驾驶系统把没见过的异形障碍物以 95% 置信度判成“空路面”）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：当 `TensorDataset(data7)` 只传入一个张量（没有标签 `y`）时，`next(iter(test_loader))` 返回的是 **单元素列表 `[X]`**，而不是裸张量 `X`！因此必须写成 `X = next(iter(test_loader))[0]` 取出张量，否则直接 `net(X)` 会报类型错误。

> ⚠️ **【PyTorch 2.x / 现代规范提示】**：下方推理与绘图代码保留了课堂原版写法；在 PyTorch 2.x 与 GPU 环境下，建议将推理包裹在 `net.eval()` 与 `with torch.inference_mode():` 中，`torch.argmax` 使用标准参数名 `dim=1`，写入 NumPy 数组时用 `.item()`（`torch.mean((guesses == i).float()).item()`），传给 `plt.bar()` 前用 `.detach().cpu().numpy()` 避免设备与类型报错。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: FFN/DUDL_FFN_CodeChallenge_missing7.ipynb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# 1. 加载并统一归一化（确保训练集与作为测试集的 "7" 尺度一致）
data = np.loadtxt(open('sample_data/mnist_train_small.csv', 'rb'), delimiter=',')
labels   = data[:, 0]
data     = data[:, 1:]
dataNorm = data / np.max(data)

dataT   = torch.tensor(dataNorm).float()
labelsT = torch.tensor(labels).long()

# 2. 利用布尔掩码剥离所有数字 "7"
where7    = (labels == 7)
dataNo7   = dataT[~where7, :]      # 训练集：不含 7
labelsNo7 = labelsT[~where7]
data7     = dataT[where7, :]       # 测试集：全是 7（不需要标签）

print('Train unique labels:', np.unique(labelsNo7))  # [0 1 2 3 4 5 6 8 9]

train_loader = DataLoader(TensorDataset(dataNo7, labelsNo7),
                          batch_size=32, shuffle=True, drop_last=True)
test_loader  = DataLoader(TensorDataset(data7),
                          batch_size=data7.shape[0])

# 3. 模型仍保持 10 个输出节点 + log_softmax + NLLLoss，仅在 dataNo7 上训练 100 epochs
# trainAcc, losses, net = function2trainTheModel()

# 4. 用从未见过的数字 "7" 测试模型，统计被误判为各数字的比例
X = next(iter(test_loader))[0]            # 单元素列表必须加 [0] 取出张量
predictions = net(X).detach()             # log 概率，shape: [N_7, 10]
guesses     = torch.argmax(predictions, axis=1)

# 统计 "7" 被误判为 0~9 每个数字的占比
probMistaken = np.zeros(10)
for i in range(10):
    probMistaken[i] = torch.mean((guesses == i).float())

plt.bar(range(10), probMistaken)
plt.xticks(range(10))
plt.xlabel('Number')
plt.ylabel('Proportion of times "7" was labeled')
plt.show()

# 查看单个 "7" 样本的还原概率分布（观察模型是否过度自信）
sample2show = 30
plt.bar(range(10), torch.exp(predictions[sample2show]))
plt.xticks(range(10))
plt.xlabel('Number')
plt.ylabel('Evidence for that number')
plt.show()
```

#### ✅ 复习速记

- 闭集分类网络遇到训练集从未出现的类别（如缺失的数字 “7”）时，会依据局部视觉相似性强行归入已有类别（逾 60% 的 “7” 被判为 “9”），且往往伴随极高的虚假置信度。
- `TensorDataset` 仅封装单个张量时，从 `DataLoader` 取 batch 必须加 `[0]` 解包。

---

<a id="l116"></a>
### L116. Universal approximation theorem（万能近似定理：深度学习的理论基石）

> 🎬 **课程直达**：[Udemy L116](https://www.udemy.com/course/deeplearning_x/learn/lecture/27844650) ｜ 📂 **所属章节**：Section 11: FFNs (Feed-Forward Networks) ｜ ⏱️ **时长**：08:31 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数学原理 / 高频面试）

#### 📌 核心内容详解

1. **什么是万能近似定理（Universal Approximation Theorem, UAT）？**
   - **核心表述**：只要一个神经网络 **足够宽（Sufficiently Wide）** 或 **足够深（Sufficiently Deep，且每层宽度不低于输入维度相关的最小瓶颈阈值，如对 `d` 维输入的 ReLU 网络需宽度 `> d`）**（包含线性加权求和与 **非多项式** 非线性激活函数，如 ReLU、Sigmoid、Tanh），它在理论上就可以在任意 **紧致定义域（闭有界集 `K`）** 上以任意高的精度 **一致近似任意连续函数** `f(x)`。
   - **深度学习的终极视角**：无论是图像分类（像素 → 类别）、房价预测（房屋特征 → 价格），还是 CNN、RNN、GAN、VAE 等一切深度架构，归根结底都只是在 **学习一个输入到输出的映射函数**——神经网络本质上就是 **“用函数来近似真实世界函数的通用函数逼近器”**。

2. **核心数学表达式逐项拆解**

```text
sup_{x ∈ K}  || f(x) - g_θ(x) ||  <  ε
```
   - `f(x)`：真实世界（Ground Truth）中客观存在的目标输入-输出映射函数；
   - `g_θ(x)`：我们的深度学习网络模型，其中 `θ` 统指模型的所有参数（可学习的权重 `W`、偏置 `b`，以及架构、超参数配置）；
   - `|| f(x) - g_θ(x) ||`：真实函数与模型预测值之间的误差距离（范数/绝对值，只关心误差大小，不关心正负号）；
   - `sup_{x ∈ K}`（Supremum，上确界）：在紧致定义域 `K` 内所有可能的输入 `x` 上取 **最大可能误差**；
   - `< ε`：对于任意预先给定的极小正数 `ε > 0`，都存在满足上述不等式的网络与参数 `θ`，即 **连最坏情况下的误差都能被压到任意小**。

3. **为什么 UAT 成立？以及它在工程实践中的巨大局限！**
   - **为什么成立（直觉）**：大量 **线性加权组合（`Wx + b`）** 与 **非线性激活函数（如 ReLU / Sigmoid）** 的叠加，就像用无数块可弯曲拼接的积木，理论上能拼凑出任意复杂的曲面与边界（严格数学证明涉及泛函分析，属高阶数学范畴）。
   - **极其关键的清醒认知——UAT 是“存在性定理”，而非“工程保证书”**：
     1. **不保证你随手建的模型能学会**：它只说明“理论上存在”这样一个网络，不保证你选的架构、优化器（如梯度下降）就能找到那组最优参数 `θ*`；
     2. **宽度爆炸与算力/数据瓶颈**：理论上单隐藏层网络就能完美分类 MNIST，但可能需要 `10¹⁶`（千万亿）个神经元和万亿张训练图片，在物理世界根本无法实现；
     3. **深度换效率**：这正是现代深度学习追求“深层网络”与特定归纳偏置（如 CNN、Transformer）的原因——用有限的参数、数据和算力，高效地逼近真实世界函数。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🎯 **【高频面试】**：**面试高频追问：“既然万能近似定理说单隐藏层神经网络就能拟合任意连续函数，为什么工业界还要费劲把网络做深（Deep Learning），而不是只做一个超宽的单层网络？”**
> - **满分回答三要点**：
>   1. **参数效率指数级差距**：浅层宽网络逼近复杂函数所需的神经元数量可能随输入维度呈 **指数级爆炸**，而深层网络通过层级特征复用（底层边缘 → 中层纹理 → 高层语义），能以指数级更少的参数达到同等表达能力；
>   2. **泛化能力**：极宽的浅层网络极易过拟合记忆训练样本，而深层结构天然蕴含层级组合的归纳偏置（Inductive Bias），泛化更强；
>   3. **可优化性**：UAT 只保证解“存在”，不保证 SGD 能搜到；配合残差连接、归一化等现代技术，深层架构在实际训练中更容易收敛到高质量解。

> 💡 **【科研与工程思维】**：时刻牢记 **“理论存在性 ≠ 实践可达性”**。遇到模型欠拟合或训练失败时，不要迷信“加大模型就一定行”，要综合排查数据规模、优化动力学、正则化与架构归纳偏置（如图像换 CNN、序列换 RNN/Transformer）。

#### 💻 官方 PyTorch / Python 核心代码

> ℹ️ 本节为纯理论与数学基础精讲，无对应代码 Notebook。

#### ✅ 复习速记

- **公式背诵**：`sup_x || f(x) - g_θ(x) || < ε` —— 只要足够宽或足够深，结合非线性激活函数的神经网络理论上能以任意精度逼近任何连续映射函数。
- **辩证理解**：UAT 仅证明理论上的 **存在性**，既不保证单层网络参数量可行，也不保证梯度下降一定能找到最优解；因此工程上仍需深层架构与恰当的归纳偏置。


---

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 6 章](./06_第6章_超参数激活函数与优化器.md) ｜ [➡️ 下一章：第 8 章](./08_第8章_数据工程模型评估与FFN里程碑.md)

# 第 16 章：Python 流程控制、文本绘图与课程彩蛋

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 15 章](./15_第15章_Python零基础入门_数据类型与函数.md)

> 📖 **所属课程**：[Mike X Cohen《A Deep Understanding of Deep Learning (with Python intro)》](https://www.udemy.com/course/deeplearning_x/)  
> 📌 **本章范围**：`L248` – `L265`（共 **18 节**） ｜ ⏱️ **累计时长**：4 小时 18 分 14 秒 ｜ 💻 **统计**：18 段 PyTorch/Python 代码 + 4 张架构/张量图示  
> 📂 **对应原课章节**：Section 30: Python intro: Flow control；Section 31: Python intro: Text and plots；Section 32: Bonus section  
> 🎯 **本章主线**：Sec 30–32：if/for/while、列表推导式、异常处理、字符串格式化、Matplotlib 可视化与课程彩蛋

---

## 📑 本章课时导航

- [L248. If-else statements（条件控制语句：if-elif-else 基础）](#l248) `(15:03)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855934)
- [L249. If-else statements, part 2（条件控制进阶：单行条件、逻辑组合与点积防御函数）](#l249) `(16:58)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855936)
- [L250. For loops（For 循环、取模运算与斐波那契数列）](#l250) `(17:37)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855938)
- [L251. Enumerate and zip（高效迭代利器：enumerate 与 zip）](#l251) `(12:11)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855944)
- [L252. Continue（循环跳过控制：continue 语句）](#l252) `(07:24)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855950)
- [L253. Initializing variables（变量预分配初始化与三种数组构建方式性能实测）](#l253) `(18:01)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855956)
- [L254. Single-line loops (list comprehension)（单行循环与列表推导式）](#l254) `(15:25)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855958)
- [L255. while loops（While 循环、无限循环排险与泊松计数器模拟）](#l255) `(19:30)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855960)
- [L256. Broadcasting in numpy（NumPy 广播机制与维度重塑）](#l256) `(15:41)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855962)
- [L257. Function error checking and handling（函数输入校验、异常抛出与 try-except 慎用原则）](#l257) `(17:42)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855964)
- [L258. Printing and string interpolation（字符串格式化输出与序数词练习）](#l258) `(17:18)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855976)
- [L259. Plotting dots and lines（Matplotlib 绘图入门：散点、折线、图例与波形）](#l259) `(12:55)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855978)
- [L260. Subplot geometry（多子图网格布局：subplots 与 ax.flatten() 迭代）](#l260) `(16:10)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855986)
- [L261. Making the graphs look nicer（图表美化、坐标轴比例与 RGB 渐变曲线）](#l261) `(18:48)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855988)
- [L262. Seaborn（统计可视化利器：Seaborn 与 Pandas 联动）](#l262) `(11:08)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855992)
- [L263. Images（矩阵与图像可视化、坐标轴翻转与希尔伯特矩阵热力图）](#l263) `(17:59)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27856002)
- [L264. Export plots in low and high resolution（高清矢量图渲染与图表导出下载）](#l264) `(07:58)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27856006)
- [L265. Bonus content（课程彩蛋与进阶学习资源）](#l265) `(00:26)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27912086)

---

<a id="l248"></a>
### L248. If-else statements（条件控制语句：if-elif-else 基础）

> 🎬 **课程直达**：[Udemy L248](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855934) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：15:03 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础 / 流程控制核心）

#### 📌 核心内容详解

1. **流程控制（Flow Control）的本质**
   - 流程控制语句是编程语言真正释放威力的起点，甚至可以被看作最原始的“人工智能（Primitive AI）”——它允许计算机根据当前数据与上下文自主做出分支决策。
2. **`if` 语句结构与缩进（Indentation）规则**
   - 基本语法：`if <conditional>:` + 换行缩进代码块。
   - **缩进即作用域**：Python 不使用花括号 `{}`，而是通过冒号 `:` 与统一的缩进空格数（Google Colab 默认 2 空格，PEP 8 工业规范推荐 4 空格）界定代码块。缩进内的语句受 `if` 控制，回到顶格缩进的语句则位于 `if` 之外，无论条件真假都会执行。
3. **条件表达式（Conditional）的隐式布尔转换（Truthiness）**
   - `if` 后的条件最终必须求值为布尔值（`True` 或 `False`）。Python 会按上下文自动做隐式转换：
     - 数值型：`0`、`0.0` → `False`，任意非零数值（如 `4`、`-1`）→ `True`。
     - 字符串与容器：`''`（空字符串）、`None` 及空容器（`[]`、`()`、`{}`）→ `False`，任意非空字符串（如 `'mike'`）或非空容器 → `True`。
4. **`if - elif - else` 多分支与短路（Short-circuit）执行流**
   - 使用 `else:` 处理主条件不成立时的默认分支（注意 `else:` 必须与 `if` 左对齐）。
   - 使用 `elif`（即 `else if` 的缩写）串联多个互斥条件。
   - **执行流特性**：自上而下依次判断，**一旦某个条件为 `True`，执行对应代码块后立即跳出整个 `if-elif-else` 结构**，后续所有 `elif` 和 `else` 均不再检查。

```text
           [ 检查 if 条件 ]
              /        \
           True        False
            /            \
   [ 执行 if 块 ]    [ 检查 elif 条件 ]
         |              /        \
         |           True        False
         |            /            \
         |    [ 执行 elif 块 ]  [ 执行 else 块 ]
         |           |              |
         +-----------+--------------+
                     v
            [ 继续执行后续代码 ]
```

5. **代码优雅性重构示例**
   - 在判断高斯随机数 `r = np.random.randn()` 正负时，相比在每个分支里重复写 `print('The number is ...')`，Mike 推荐先用分支给状态变量赋值（`outcome = 'positive'` / `'negative'`），最后统一执行一次 `print('The number is ' + outcome)`，减少重复代码（DRY 原则）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：`==` 是相等性比较运算符（适用于数值与字符串），而 `=` 是赋值运算符；`if-elif-else` 链中各分支是严格互斥的，只会命中第一个为 `True` 的分支。

> 💡 **【科研与工程思维】**：Mike 强调良好的 Notebook 习惯——**将所有第三方库（如 `import numpy as np`）统一放在脚本/Notebook 最顶部的第一个 Cell 中导入**，而不是散落在代码中间，显著提升代码可读性与可复现性。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 字符串中包含英文撇号（如 `"OK, I'll try it."`）时，外层应改用双引号 `""`，否则单引号会提前闭合导致语法错误。
> 2. 切勿混用 Tab 与空格缩进；在团队协作和 PyTorch 工程中统一采用 4 空格缩进（PEP 8）。
> 3. **浮点数精度比较陷阱**：二进制浮点存在舍入误差，`0.1 + 0.2 == 0.3` 求值为 `False`！判断浮点数是否相等切忌直接用 `==`，应改用 `math.isclose(a, b)` 或 `np.isclose(a, b)`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (If-else statements)
import numpy as np

# 1. 隐式布尔转换演示
if 4:
    print('非零数字转为 True')
if 0:
    print('不会被打印：0 转为 False')
if '':
    print('不会被打印：空字符串转为 False')

# 2. if-else 优雅写法：判断标准正态随机数正负
r = np.random.randn()
if r > 0:
    outcome = 'positive.'
else:
    outcome = 'negative.'
print('The number is ' + outcome)

# 3. if-elif-else 多分支（字符串匹配）
caketype = 'carrot'

if caketype == 'carrot':
    print('Total yum!')
elif caketype == 'chocolate':
    print('Yummy as well')
elif caketype == 'fruitcake':
    print('Is this thing good for me?')
else:
    print("OK, I'll try it.")
```

#### ✅ 复习速记

- `if` 条件支持隐式布尔转换：`0` 和空字符串 `''` 为 `False`，非零数和非空字符串为 `True`。
- `if-elif-else` 自上而下匹配，命中第一个 `True` 后直接跳出整个条件块。
- 所有 `import` 语句集中写在脚本或 Notebook 最顶部是标准工程规范。

---

<a id="l249"></a>
### L249. If-else statements, part 2（条件控制进阶：单行条件、逻辑组合与点积防御函数）

> 🎬 **课程直达**：[Udemy L249](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855936) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：16:58 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础 / 线性代数基础）

#### 📌 核心内容详解

1. **单行 `if` 与三元条件表达式（Ternary Expression）**
   - **单行 `if`**：直接将简短语句写在冒号后，如 `if caketype[0] == 'c': print('Probably carrot cake.')`（仅适用于极短的单行逻辑，否则严重损害可读性）。
   - **单行 `if-else`（三元表达式）**：语法顺序发生变化——`<True时执行的表达式> if <conditional> else <False时执行的表达式>`。
2. **大小写敏感与字符串归一化**
   - Python 严格区分大小写（`'C' != 'c'`）。实际工程中常用 `.lower()` 或 `.upper()` 先统一大小写再比较，如 `caketype[0].lower() == 'c'`。
3. **复合条件（Conjunctive Conditionals）**
   - 使用逻辑运算符 `and`（全真才真）、`or`（一真即真）、`not`（取反）组合多个条件，整个表达式最终归约为单个布尔值。
4. **核心实战练习：带输入校验的向量点积（Dot Product）函数**
   - **数学定义**：点积是整个线性代数与深度学习最核心的基础运算（几乎所有全连接层、卷积、注意力机制都建立在点积之上）。给定两个等长向量 `a`、`b`，点积为逐元素相乘再求和：
     - `a · b = Σᵢ aᵢ × bᵢ`
     - 示例：`[1, 2, 3] · [0, 4, 1] = 1×0 + 2×4 + 3×1 = 11`。
   - **防御性编程（Defensive Programming）四步设计**：
     1. 用 `isinstance(a, np.ndarray)` 和 `isinstance(b, np.ndarray)` 检查两输入是否均为 NumPy 数组；
     2. 若类型不符，使用 `raise Exception('Inputs must be numpy arrays')` 抛出清晰报错并中止函数；
     3. 用 `len(a) != len(b)` 检查两向量长度是否一致，否则抛出异常；
     4. 校验通过后计算并返回 `np.sum(a * b)`（等价于 `np.dot(a, b)`）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：点积（Dot Product）是深度学习的基石运算，计算公式为逐元素乘积之和 `np.sum(a * b)`；在 Python 中用 `isinstance(obj, cls)` 进行类型检查比 `type(obj) == cls` 更规范且支持子类继承。

> 💡 **【科研与工程思维】**：Mike 展示了极佳的编码工作流——**先写注释骨架（Comment Skeleton）梳理每一步逻辑，再自底向上或先验证正常路径（Happy Path），最后补全边界校验与异常测试**。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：三元表达式 `A if cond else B` 适合用于简短赋值（如 `device = 'cuda' if torch.cuda.is_available() else 'cpu'`），切忌嵌套多层三元表达式导致代码难以维护。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (If-else statements, part 2)
import numpy as np

# 1. 单行 if-else（三元表达式）与大小写归一化
caketype = 'Carrot'
print('Probably carrot cake.') if caketype[0].lower() == 'c' else print('I dunno.')

# 2. 复合条件
if 1 < 3 and 4 == 4:
    print('Both conditionals are true')
else:
    print('At least one conditional is false')

# 3. 练习解答：带输入合法性校验的点积函数
def dotproduct(a, b):
    # 检查两个输入是否均为 numpy ndarray
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        raise Exception('Inputs must be numpy arrays')

    # 检查两个向量长度是否相等
    if len(a) != len(b):
        raise Exception('Inputs must be the same length')

    # 计算并返回点积（等价于 np.dot(a, b)）
    return np.sum(a * b)

# 测试正常与异常情况
a = np.array([1, 2, 3, 4])
b = np.array([-1, 2, 12, -5])
print('dotproduct(a, b) =', dotproduct(a, b))  # 输出: 19
print('np.dot(a, b)     =', np.dot(a, b))      # 输出: 19
```

#### ✅ 复习速记

- 单行条件表达式语法：`expr_true if condition else expr_false`。
- 向量点积定义：`a · b = Σᵢ aᵢbᵢ`，要求两向量长度严格相等。
- 类型校验用 `isinstance(x, np.ndarray)`，主动报错用 `raise Exception('...')`。

---

<a id="l250"></a>
### L250. For loops（For 循环、取模运算与斐波那契数列）

> 🎬 **课程直达**：[Udemy L250](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855938) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：17:37 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **`for` 循环基础与 `range()` 左闭右开原则**
   - 语法：`for i in range(6):`，循环变量 `i` 无需提前初始化，Python 会在每轮迭代结束时自动递增（无需像 C 语言那样手写 `i++`）。
   - `range(stop)` 默认从 `0` 开始，到 `stop - 1` 结束（**上界不包含 / Exclusive Upper Bound**）；`range(start, stop)` 则从 `start` 到 `stop - 1`。
2. **索引遍历 vs 直接遍历可迭代对象（Iterable）**
   - **硬编码 vs 软编码（Hard-coding vs Soft-coding）**：遍历数组 `numbers = np.linspace(3, 17.1, 22)` 时，应使用 `range(len(numbers))` 而非写死 `range(22)`，确保上游长度变化时不报错。
   - **直接遍历可迭代对象**：写 `for x in numbers:` 时，`x` 直接取得数组中的每个元素值（浮点数），而非整数索引。若误把浮点元素 `x` 当作下标去索引 `numbers[x]`，会直接触发 `IndexError`！
3. **取模运算符 `%`（Modulus）与奇偶性（Parity）判断**
   - `a % b` 返回 `a` 除以 `b` 后的余数（如 `5 % 2 == 1`，`6 % 2 == 0`）。
   - 最常见用途是判断奇偶性：`n % 2 == 0` 为偶数，`n % 2 == 1` 为奇数。
4. **嵌套流程控制与相对缩进**
   - 可在 `for` 循环中嵌套 `if-else` 甚至内层 `for` 循环。缩进层级是**相对的**（每进入一层控制语句增加一级缩进）。代码较长时可配合空行和注释（如 `# end of if`）保持层次清晰。
5. **核心实战练习：斐波那契数列（Fibonacci Series）**
   - 数学规则：从 `[0, 1]` 起步，后续每一项等于前两项之和：`Fₙ = Fₙ₋₁ + Fₙ₋₂`（`0, 1, 1, 2, 3, 5, 8, 13, ...`）。
   - 实现技巧：用列表负索引切片 `v[-2:]` 取出最后两个元素，通过 `v.append(sum(v[-2:]))` 动态追加。注意若初始列表已有 2 个元素 `[0, 1]`，为精确输出 `N` 个数，循环次数应为 `range(N - 2)`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：明确区分 `for i in range(len(arr)):`（`i` 是整数下标）与 `for x in arr:`（`x` 是数组元素本身），这是初学者最容易混淆的语法点。

> 💡 **【科研与工程思维】**：**始终坚持软编码（Soft-coding）**——在深度学习训练循环中，永远使用 `len(dataloader)`、`X.shape[0]` 等动态属性代替写死的魔数（Magic Numbers），避免修改超参数后出现隐蔽的维度越界。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：Python 的 `range(N)` 和切片均为**左闭右开 `[0, N)`**，共 `N` 项，最大值为 `N - 1`。在写训练 epoch 循环 `for epoch in range(num_epochs):` 时，最后一轮的索引是 `num_epochs - 1`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (For loops)
import numpy as np

# 1. 软编码索引遍历 vs 直接迭代可迭代对象
numbers = np.linspace(3, 17.1, 22)
for i in range(len(numbers)):
    x = numbers[i]
    print('Iteration ' + str(i) + ' has a value of ' + str(x))

# 直接遍历元素（注意：此时 val 是浮点数，不可作索引）
for val in numbers:
    pass

# 2. 嵌套流程控制：利用取模运算符 % 判断奇偶性
for n in range(10):
    if n % 2 == 0:
        print(str(n) + ' is an even number.')
    else:
        print(str(n) + ' is an odd number.')

# 3. 练习解答：生成指定长度 N 的斐波那契数列
def fibseq(N):
    v = [0, 1]
    for i in range(N - 2):
        v.append(sum(v[-2:]))
    print(v)

fibseq(7)  # 输出: [0, 1, 1, 2, 3, 5, 8]
```

#### ✅ 复习速记

- `range(a, b)` 生成整数序列 `[a, b)`，不包含上界 `b`。
- `n % 2 == 0` 判定偶数，可用于每间隔固定 epoch 打印日志（如 `if epoch % 10 == 0:`）。
- 列表负切片 `v[-2:]` 简洁提取最后两个元素。

---

<a id="l251"></a>
### L251. Enumerate and zip（高效迭代利器：enumerate 与 zip）

> 🎬 **课程直达**：[Udemy L251](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855944) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：12:11 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战）

#### 📌 核心内容详解

1. **`enumerate()`：同时获取索引与元素**
   - 传统写法需要 `for i in range(len(ns)): n = ns[i]`。
   - 使用 `for i, n in enumerate(ns):` 时，`enumerate` 在每轮迭代自动解包出一个二元组 `(索引 i, 对应元素 n)`，代码更紧凑且不易出错。
   - **字符串元音标注实例**：初始化零向量 `vowels = np.zeros(len(text))`，通过 `for i, l in enumerate(text):`，若 `l in 'aeiou'` 则置 `vowels[i] = 1`，优雅完成位置标记。
2. **`zip()`：多序列并行打包迭代**
   - 类比压缩文件（`.zip`），`zip(listA, listB)` 将多个可迭代对象的对应位置元素“拉链式”配对。
   - 在 `for a, b in zip(listA, listB):` 中，每轮自动解包出各列表的第 `i` 个元素（支持 2 个、3 个乃至任意多个可迭代对象）。
3. **不等长序列的 `zip()` 实验**
   - Mike 通过实证实验对比两种假设（报错 vs 按短截断）：当 `len(listA) == 4` 且 `len(listB) == 6` 时，**Python 不会报错，而是静默截断到最短可迭代对象的长度（输出 4 对）**。
4. **核心实战练习：用 `zip()` + `dict()` 一行构造字典**
   - 给定 `names = ['alpha', 'beta', 'gamma']` 与 `values = [10, 20, 30]`，直接调用 `dict(zip(names, values))` 即可一步生成键值映射字典 `{'alpha': 10, 'beta': 20, 'gamma': 30}`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：`enumerate()` 在整个深度学习课程中极高频出现（例如 `for batch_idx, (X, y) in enumerate(train_loader):`）；`dict(zip(keys, vals))` 是将两个平行列表转为字典的 Pythonic 经典写法。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：`zip()` 遇到长度不一致的列表时会**静默截断（Silent Truncation）** 而不抛异常！在将特征列表与标签列表打包时，务必先用 `assert len(X) == len(y)` 校验长度，避免数据错位或样本无声丢失（Python 3.10+ 也可传 `zip(a, b, strict=True)` 强制报错）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (Enumerate and zip)
import numpy as np

# 1. enumerate 遍历数值数组
ns = np.linspace(-5, 5, 7)
for i, n in enumerate(ns):
    print('Index ' + str(i) + ' has a value of ' + str(n))

# 2. enumerate 遍历字符串并标记元音位置
text = 'Hello, my name is Mike'
vowels = np.zeros(len(text))
for i, l in enumerate(text):
    if l in 'aeiou':
        vowels[i] = 1
print('Vowels mask:', vowels)

# 3. zip 并行遍历两个列表（不等长时自动按最短截断）
listA = [3, 4, 5, 63]
listB = ['q', 'w', 'e', 'r', 't', 'y']
for a, b in zip(listA, listB):
    print(str(a) + ' ' + b)

# 4. 练习解答：使用 zip 与 dict 一行构建字典
names  = ['alpha', 'beta', 'gamma']
values = [10, 20, 30]
D = dict(zip(names, values))
print(D)           # {'alpha': 10, 'beta': 20, 'gamma': 30}
print(D['alpha'])  # 10
```

#### ✅ 复习速记

- `for i, val in enumerate(seq):` 同时拿索引和元素，告别冗长的 `range(len(seq))`。
- `zip(a, b)` 默认按最短序列长度截断，不会报错。
- `dict(zip(keys, values))` 是构造字典的高频惯用法。

---

<a id="l252"></a>
### L252. Continue（循环跳过控制：continue 语句）

> 🎬 **课程直达**：[Udemy L252](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855950) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：07:24 ｜ 🏷️ **重要程度**：⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **`continue` 的真实语义**
   - Mike 幽默地吐槽 `continue` 这个关键字容易让人误解——它在循环中的实际含义其实是“**不要继续执行本轮剩余代码，立即跳回循环顶部进入下一轮迭代（Skip）**”。
   - 数值过滤示例：遍历 `range(10)`，若 `i % 2 == 0` 则执行 `continue`，跳过后续 `print(i)`，最终仅打印奇数。
2. **科研工程中的高频实战场景（断点续跑 / 缓存跳过）**
   - 在处理 40~50 个耗时数小时的数据文件或深度学习实验 checkpoint 时，标准写法是在循环开头做“守卫检查（Guard Clause）”：

```text
for file in datafiles:
    if 结果文件已存在:
        continue  # 跳过已完成的耗时计算，直接处理下一个文件
    # 否则执行数百行核心训练/分析代码...
```

   - 这种写法能避免整个主体代码被裹在一层深深的 `if-else` 缩进里，大幅提高可读性。
3. **核心实战练习：大小写不敏感地过滤元音**
   - 原始文本 `'HellO, my name is MikE'` 中包含大写元音 `O` 和 `E`，仅判断 `if i in 'aeiou':` 会漏掉大写字母。
   - **两种标准解法**：
     1. 扩充匹配集合：`if i in 'aeiouAEIOU': continue`；
     2. 大小写归一化（更通用推荐）：`if i.lower() in 'aeiou': continue`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：区分 `continue` 与 `break`——`continue` 仅跳过**当前这一轮**迭代的剩余代码，循环继续；`break` 则是彻底终止整个循环。

> 💡 **【科研与工程思维】**：在大规模消融实验或数据预处理脚本中，在循环顶部用 `if os.path.exists(out_path): continue` 实现轻量级断点续跑，是科研工程中非常实用的省时技巧。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (Continue)

# 1. 跳过所有偶数，仅打印奇数
for i in range(10):
    if i % 2 == 0:
        continue
    print(i)

# 2. 练习解答：跳过所有大小写元音，仅打印其余字符
text = 'HellO, my name is MikE'

# 解法一：统一转小写再判断（推荐）
for ch in text:
    if ch.lower() in 'aeiou':
        continue
    print(ch)

# 解法二：显式列出大小写元音集合
# for ch in text:
#     if ch in 'aeiouAEIOU':
#         continue
#     print(ch)
```

#### ✅ 复习速记

- `continue` = 跳过本轮循环剩余语句，直接开始下一轮迭代。
- 用 `ch.lower() in 'aeiou'` 可优雅处理大小写不敏感匹配。

---

<a id="l253"></a>
### L253. Initializing variables（变量预分配初始化与三种数组构建方式性能实测）

> 🎬 **课程直达**：[Udemy L253](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855956) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：18:01 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 性能优化 / PyTorch实战）

#### 📌 核心内容详解

1. **为什么循环前必须初始化变量？**
   - 直接在循环中执行 `r[i] = i**2` 会触发 `NameError: name 'r' is not defined`；若初始化为空列表 `r = []` 再直接下标赋值，则会触发 `IndexError: list assignment index out of range`。
2. **变量预分配（Pre-allocation）与删除**
   - **NumPy 预分配**：
     - `np.zeros(N)`：创建长度为 `N`、默认类型为 `float` 的全零数组（深度学习中用于记录 `losses = np.zeros(num_epochs)`、`trainAcc = np.zeros(num_epochs)` 等指标的最标准做法）。
     - `np.full(10, 7.8)`：用指定常数填充数组。
     - **多维矩阵陷阱**：`np.random.randn(4, 5)` 接受分散的位置参数，而 `np.zeros((4, 5))` 的第一个参数是 `shape`（整数或元组），第二个参数是 `dtype`，因此**创建二维全零矩阵必须加双层括号** `np.zeros((4, 5))`！
   - **列表重复初始化**：`toc = [0] * 3` 利用列表乘法快速创建 `[0, 0, 0]`。
   - **删除变量**：`del r` 将变量从 Python 内存命名空间中移除。
3. **核心性能对比实验（`N = 10,000`）**：使用 `time.perf_counter()` 进行 `tic / toc` 毫秒级计时，对比三种构建数组 `r[i] = i²` 的方式：

| 构建方式 | 核心代码 | 典型耗时（`N = 10,000`） | 底层机制与工程评价 |
| :--- | :--- | :--- | :--- |
| **1. `list.append()`** | `r = []; r.append(i**2)` | 约 `3.5 ~ 5 ms` | Python 列表采用摊还 O(1) 动态扩容，速度极快 |
| **2. `np.append()`** | `r = np.array([]); r = np.append(r, i**2)` | **约 `77 ms`（慢 ~20 倍！）** | **每次循环都重新分配整块连续内存并复制全部旧数据，总复杂度退化为 O(N²)** |
| **3. `np.zeros(N)` 预分配** | `r = np.zeros(N); r[i] = i**2` | 约 `3.5 ~ 5 ms` | 一次性申请定长连续内存，原地写入，速度最快且内存友好 |

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**严禁在循环内部反复调用 `np.append()`！** 它每次都会复制整个数组，时间复杂度为 O(N²)，数据量大时耗时呈爆炸式增长。正确做法是**已知长度用 `np.zeros(N)` 预分配，未知长度用 `list.append()` 收集后再统一转 `np.array()`**。

> 💡 **【科研与工程思维】**：Mike 强调两大实战习惯：① 增量式开发（写几行就运行验证，切忌一口气写完几十行再排错）；② 养成用 `time.perf_counter()` 实测性能的习惯，因为深度学习训练耗时极长，细微的代码低效会被放大成数小时的浪费。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. `np.zeros((4, 5))` 与 `torch.zeros((4, 5))` 相比，PyTorch 同时兼容 `torch.zeros(4, 5)` 和 `torch.zeros((4, 5))`，但在 NumPy 中写 `np.zeros(4, 5)` 会直接报 `TypeError: Cannot interpret '5' as a data type`！
> 2. 同理，在 PyTorch 循环中切忌反复 `torch.cat()` 拼接张量，应先用 Python `list.append(tensor)` 收集，循环结束后一次性 `torch.cat(tensor_list, dim=0)`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (Initializing variables)
import numpy as np
import time

# 1. 多维零矩阵初始化（注意双层括号传 shape 元组）
M = np.zeros((4, 5))
print('M.shape:', M.shape)  # (4, 5)

# 2. 练习解答：三种数组构建方式的性能基准测试（N = 10,000）
N = 10000
toc = [0] * 3  # 列表乘法初始化耗时记录数组

# 方法 1：list.append
tic = time.perf_counter()
r1 = []
for i in range(N):
    r1.append(i**2)
toc[0] = (time.perf_counter() - tic) * 1000

# 方法 2：np.append（反面教材，每次重建拷贝数组）
tic = time.perf_counter()
r2 = np.array([])
for i in range(N):
    r2 = np.append(r2, i**2)
toc[1] = (time.perf_counter() - tic) * 1000

# 方法 3：np.zeros 预分配（推荐）
tic = time.perf_counter()
r3 = np.zeros(N)
for i in range(N):
    r3[i] = i**2
toc[2] = (time.perf_counter() - tic) * 1000

print(f'list.append: {toc[0]:.2f} ms | np.append: {toc[1]:.2f} ms | np.zeros: {toc[2]:.2f} ms')
```

#### ✅ 复习速记

- 已知数组大小时优先 `np.zeros(N)` 预分配；未知大小时用 `list.append()` 最后转 `np.array()`；绝对避免循环内 `np.append()`。
- `np.zeros((rows, cols))` 必须将形状作为元组传入（双层括号）。
- 使用 `time.perf_counter()` 进行高精度 `tic-toc` 耗时基准测试。

---

<a id="l254"></a>
### L254. Single-line loops (list comprehension)（单行循环与列表推导式）

> 🎬 **课程直达**：[Udemy L254](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855958) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：15:25 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **`random.randint(a, b)` 的边界陷阱**
   - Python 标准库 `random.randint(1, 10)` 返回 `[1, 10]` 之间的随机整数，**左右两端均包含（Inclusive Upper Bound）**！这与 Python 中绝大多数遵循左闭右开的接口（如 `range()`、`np.arange()`、`np.random.randint()`、切片）截然相反，极易踩坑。
2. **列表推导式（List Comprehension）核心语法**
   - **基础形式**：`lst = [i**2 for i in range(10)]`（先写每次迭代的表达式，再写 `for` 子句）。
   - **带过滤条件（`if` 在右侧）**：`lst = [i**2 for i in range(10) if i > 5]`，仅当条件满足时才计算并纳入列表（输出 `[36, 49, 64, 81]`）。
   - **带 `if-else` 分支（三元表达式在左侧）**：`nl = ['odd' if i % 2 == 1 else i for i in range(10)]`，此时 `for` 在最右，左侧是完整的三元条件表达式。
3. **`[print(i**2) for i in range(10)]` 产生 `[None, None, ...]` 的原因**
   - `print()` 函数的返回值是特殊的 `NoneType` 对象 `None`。列表推导式会把每次迭代的返回值收集成新列表，因此交互式 Notebook 会打印出一个全是 `None` 的列表。
   - 在 Jupyter / Colab 中，可以在行尾加分号 `;` 抑制最后一个表达式的返回值打印（如 `[print(w[0]) for w in text];`）。
4. **三大核心实战练习**
   - **练习 1**：从单词列表提取每个单词首字母拼出 `PYthon`（忽略大小写即为 `python`）：`[print(word[0]) for word in text];`（或 `[word[0] for word in text]`）。
   - **练习 2**：将 `0~9` 中的奇数替换为 `'odd'`、偶数保留原值：`['odd' if i % 2 == 1 else i for i in range(10)]`。
   - **练习 3**：不使用 NumPy，用列表推导式复现 `x1 = np.linspace(-3, 3, 11)` 与 `y1 = x1**2`：
     - 先用 `range(-5, 6)` 得到 11 个均匀整数 `-5, -4, ..., 5`，再乘以缩放因子 `3 / 5` 映射到 `[-3, 3]`（注：Mike 在视频口误说成 `5/3`，实际把 `±5` 缩放到 `±3` 的数学因子应为 `3/5`），即 `x2 = [i * 3 / 5 for i in range(-5, 6)]`，然后 `y2 = [i**2 for i in x2]`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：记住列表推导式两种条件位置——**过滤用后置 `if`**（`[f(x) for x in seq if cond]`），**二选一映射用前置三元 `if-else`**（`[a if cond else b for x in seq]`）。

> 💡 **【科研与工程思维】**：列表推导式紧凑、执行快，但只适合单步简短逻辑；若逻辑复杂或需要多行计算，应果断退回标准 `for` 循环以保证代码可读性。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 千万别混用 `random.randint(a, b)`（闭区间 `[a, b]`）与 `np.random.randint(a, b)` / `torch.randint(a, b, size)`（半开区间 `[a, b)`）！
> 2. 切勿为了追求“一行炫技”而用列表推导式包裹 `print()` 或产生副作用的函数（会白白分配一个装满 `None` 的垃圾列表）。
> 3. **列表推导式 `[...]` vs 生成器表达式 `(...)`**：列表推导式会一次性在内存中构建完整列表；若处理海量数据仅用于单次流式聚合（如 `sum(i**2 for i in range(10**7))`），改用圆括号生成器表达式可惰性按需计算，内存占用为 O(1)。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (List comprehension)
import random
import numpy as np

# 1. random.randint 是闭区间 [a, b]（包含上界！）
r = random.randint(1, 10)
print('r is large') if r > 5 else print('r is small')

# 2. 基础列表推导式 & 后置 if 过滤
lst_sq = [i**2 for i in range(10)]
lst_gt5 = [i**2 for i in range(10) if i > 5]  # [36, 49, 64, 81]

# 3. 练习 1：提取单词首字母
text = ['Promising', 'Yves', 'that', 'home', 'on', 'nobb']
first_letters = [word[0] for word in text]
print(''.join(first_letters))  # PYthon（转全小写 ''.join(first_letters).lower() -> 'python'）

# 4. 练习 2：前置 if-else 替换奇数为 'odd'
nl = ['odd' if i % 2 == 1 else i for i in range(10)]
print(nl)  # [0, 'odd', 2, 'odd', 4, 'odd', 6, 'odd', 8, 'odd']

# 5. 练习 3：不依赖 NumPy 复现 linspace(-3, 3, 11) 及其平方
x1 = np.linspace(-3, 3, 11)
y1 = x1**2

x2 = [i * 3 / 5 for i in range(-5, 6)]
y2 = [i**2 for i in x2]
print('NumPy:', x1)
print('List :', x2)
```

#### ✅ 复习速记

- 过滤条件放右侧：`[x**2 for x in seq if x > 0]`；条件赋值放左侧：`[a if cond else b for x in seq]`。
- `random.randint(1, 10)` 包含 10，`np.random.randint(1, 10)` 与 `range(1, 10)` 不包含 10。
- `print()` 返回 `None`，在 Notebook 行尾加 `;` 可隐藏单元格输出。

---

<a id="l255"></a>
### L255. while loops（While 循环、无限循环排险与泊松计数器模拟）

> 🎬 **课程直达**：[Udemy L255](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855960) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：19:30 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础 / 随机过程模拟）

#### 📌 核心内容详解

1. **`while` 循环的本质与三种经典写法**
   - `while` 循环像 `for` 循环与 `if` 语句的结合体：只要条件表达式为 `True`，就会不断重复执行缩进体内的代码。与 `for` 不同，循环变量必须**手动初始化**并**手动更新**（如 `i = 0`、`i += 1`，等价于 `i = i + 1`）。
   - **写法一（布尔开关 `toggle`）**：`toggle = True; while toggle: ... if i == 8: toggle = False`。特点：置为 `False` 后，本轮循环体剩余代码仍会执行完，回到顶部检查时才退出。
   - **写法二（`while True:` + `break`）**：触发 `break` 时**立即中止并跳出循环**，后续代码不再执行。
   - **写法三（条件不等式）**：`while i < 8:`，最简洁直观。
2. **无限循环（Infinite Loop）与强制中断**
   - 如果误把 `i += 1` 放进永远不满足的 `if` 分支里，条件将恒为 `True`，程序陷入死循环。在 Colab / Jupyter 中再次点击运行按钮（或命令行按 `Ctrl + C`）可发送 `KeyboardInterrupt` 强制中止。
3. **`for` 循环 vs `while` 循环选型准则**
   - **优先用 `for`**：预先知道确切迭代次数（例如固定训练 `num_epochs = 100` 轮）。
   - **优先用 `while`**：**事先不知道需要迭代多少次**，必须持续运行直到满足某个动态收敛或阈值条件（例如早停 Early Stopping、迭代收敛到误差 `loss < 1e-4`、随机过程采样）。
4. **核心实战练习：神经科学泊松计数器（Poisson Counter）**
   - **背景**：Mike 作为计算神经科学家，常用泊松过程模拟大脑神经元的随机发放次数（Spike Count）。
   - **Knuth 泊松采样算法步骤**：
     1. 设定目标阈值：`target = e⁻λ`（代码中用 `np.exp(-lam)`，例如 `λ = 10` 时 `target ≈ 4.54 × 10⁻⁵`）；
     2. 初始化计数与当前乘积：`counter, currval = 0, 1`；
     3. 当 `currval > target` 时，循环执行：`counter += 1`，并将 `currval *= np.random.rand()`（乘以 `(0, 1)` 均匀分布随机数，不断衰减 `currval`）；
     4. 一旦 `currval ≤ target` 跳出循环，返回 `counter`（注：标准 Knuth 泊松采样算法返回 `counter - 1` 才严格服从均值 `λ` 的泊松分布；课程原版直接返回 `counter`，期望为 `λ + 1`，在大 `λ` 下近似 `λ`）。
   - **思考题**：如果把 `while currval > target:` 误写成 `if currval > target:`，代码语法合法但只会执行 1 次判断，最终永远返回 `1`（或 `0`）！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：`for` 用于已知次数的遍历，`while` 用于未知次数、依赖动态退出条件的循环；`break` 立即退出当前循环，而布尔开关 `toggle = False` 会跑完当前轮次的剩余语句再退出。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 泊松计数器必须使用均匀分布 `np.random.rand()`（取值 `[0, 1)`），**绝不能误写成标准正态分布 `np.random.randn()`**（会生成负数甚至大于 1 的数，彻底破坏算法）！
> 2. 写 `while` 循环时建议在工程中加上最大迭代步数保护（如 `while loss > tol and step < max_steps:`），防止模型不收敛导致训练脚本陷入死循环。
> 3. **`for...else` / `while...else` 触发条件（高频误解点）**：Python 循环支持附带 `else:` 块，它**仅在循环正常结束（未被 `break` 中断）时才执行**；若循环因 `break` 提前退出，则跳过 `else`（常用于“遍历查找目标，未找到时执行兜底逻辑”）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (while loops)
import numpy as np

# 1. while 循环的三种等价风格
# (a) 开关变量 toggle
toggle, i = True, 0
while toggle:
    i += 1
    if i == 8:
        toggle = False

# (b) while True + break（立即跳出）
i = 0
while True:
    i += 1
    if i == 8:
        break

# (c) 直接条件判断（最简洁）
i = 0
while i < 8:
    i += 1

# 2. 练习解答：泊松计数器（Poisson Counter）
def poissonCounter(lam):
    # 步骤 1-2：设定阈值 e^(-λ) 并初始化变量
    target = np.exp(-lam)
    counter, currval = 0, 1

    # 步骤 3-4：不断乘以 [0, 1) 均匀随机数，直至跌破 target
    while currval > target:
        counter += 1
        currval *= np.random.rand()  # 注意是 rand() 而非 randn()！

    # 步骤 5：返回计数值（严格服从 Poisson(λ) 的标准 Knuth 算法需 return counter - 1）
    return counter

# 连续采样验证随机性（原版返回 counter 均值约为 λ + 1 = 11；return counter - 1 时均值约为 λ = 10）
samples = [poissonCounter(10) for _ in range(10)]
print('Poisson(λ=10) samples:', samples)
```

#### ✅ 复习速记

- 已知迭代次数用 `for`，未知迭代次数（依赖动态停止条件）用 `while`。
- `break` 立即结束循环，`toggle = False` 跑完本轮剩余语句后在顶部判断退出。
- `np.random.rand()` 是 `[0, 1)` 均匀分布，`np.random.randn()` 是均值 0 方差 1 的标准正态分布。

---

<a id="l256"></a>
### L256. Broadcasting in numpy（NumPy 广播机制与维度重塑）

> 🎬 **课程直达**：[Udemy L256](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855962) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：15:41 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试 / PyTorch实战）

#### 📌 核心内容详解

1. **什么是广播（Broadcasting）？**
   - 在严格线性代数中，形状为 `(4, 3)` 的矩阵 `X` 与长度为 `3` 的向量 `w` 不能直接相加。
   - 但在 NumPy 和 PyTorch 中，直接写 `Z = X + w` 完全合法且极快！底层自动把 `w` 沿行方向“虚拟复制扩展”为 `(4, 3)` 后逐元素相加（无需手写 `for i in range(X.shape[0]):` 循环，且不额外复制真实内存）。
   - 广播同样适用于减法 `-`、乘法 `*`、除法 `/` 等逐元素运算，在深度学习中无处不在（如线性层加偏置 `XW + b`、BatchNorm 减均值除标准差）。
2. **行广播（Row-wise） vs 列广播（Column-wise）**
   - **行广播**：当 `X` 形状为 `(4, 3)`，`w` 为一维数组 `(3,)` 或行向量 `(1, 3)` 时，`X + w` 自动沿每一行广播。
   - **列广播**：当要把长度为 `4` 的向量 `v` 广播到 `X` 的每一列时，**必须显式将 `v` 变为二维列向量 `(4, 1)`**！否则一维 `(4,)` 无法与 `(4, 3)` 尾部对齐，会直接报错。
   - **构造列向量的三种常用方法**：
     1. 嵌套方括号：`v = np.array([[-1], [0], [1], [0]])`；
     2. 指定最小维度再转置：`v = np.array([-1, 0, 1, 0], ndmin=2).T`；
     3. 维度重塑（最推荐）：`v.reshape(-1, 1)`（`-1` 让 NumPy 自动推断该维度大小）。

```text
行广播 (4, 3) + (3,)          列广播 (4, 3) * (4, 1)
[1 2 3]                       [1 2 3]   [-1]   [-1 -2 -3]
[2 3 4] + [10 20 30]          [2 3 4] * [ 0] = [ 0  0  0]
[3 4 5]   (自动扩为4行)       [3 4 5]   [ 1]   [ 3  4  5]
[4 5 6]                       [4 5 6]   [ 0]   [ 0  0  0]
```

3. **核心实战练习：向量重塑、平铺与列广播综合演练**
   - `v = np.arange(9)` → 形状 `(9,)`；
   - `M = np.reshape(v, (3, 3))` → 重塑为 `(3, 3)` 矩阵；
   - `C = np.tile(M, (3, 1))` → 沿行方向重复 3 次、列方向重复 1 次，得到 `(9, 3)` 矩阵（注意 `np.tile` 传入的是**重复次数 `(3, 1)`**，不是目标尺寸 `(9, 3)`！）；
   - `B = C * np.reshape(v, (-1, 1))` → 将 `v` 变为 `(9, 1)` 列向量后与 `(9, 3)` 矩阵列广播相乘。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🎯 **【高频面试】**：NumPy / PyTorch 广播匹配规则（从**最右侧尾部维度**向左逐维对齐）：两个维度兼容当且仅当① 两者相等，或② 其中一个为 `1`（缺失的高维自动在左侧补 `1`）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 千万注意一维数组 `(N,)` 与二维列向量 `(N, 1)` 的区别！在计算损失函数时，若预测值 `y_hat` 形状为 `(B, 1)` 而标签 `y` 为 `(B,)`，相减 `y_hat - y` 会意外触发广播生成 `(B, B)` 的错误大矩阵，导致训练彻底崩溃！
> 2. `np.tile(M, (3, 1))` 的第二个参数是**各轴重复倍数**，不是最终输出的矩阵形状。
> 3. 直接修改 `X[i, :] += w` 会原地覆盖原矩阵 `X`；如需保留原数据，应提前用 `Y = np.zeros_like(X)` 或 `copy.deepcopy(X)`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (Broadcasting in numpy)
import numpy as np

# 1. 行广播与列广播演示
X = np.array([[1, 2, 3],
              [2, 3, 4],
              [3, 4, 5],
              [4, 5, 6]])            # shape: (4, 3)

w = np.array([10, 20, 30])           # shape: (3,) -> 行广播
Z_row = X + w                        # shape: (4, 3)

v = np.array([-1, 0, 1, 0], ndmin=2).T  # shape: (4, 1) -> 列广播
Z_col = X * v                        # shape: (4, 3)

# 2. 练习解答：arange + reshape + tile + 列广播
v = np.arange(9)                     # shape: (9,)
M = np.reshape(v, (3, 3))            # shape: (3, 3)
C = np.tile(M, (3, 1))               # shape: (9, 3)，纵向平铺3次、横向1次
B = C * np.reshape(v, (-1, 1))       # (9, 3) * (9, 1) -> (9, 3)

print('M:\n', M)
print('C.shape:', C.shape, '| B.shape:', B.shape)
print('B[:3]:\n', B[:3])
```

#### ✅ 复习速记

- 广播从最右维度对齐：维度相等或其中之一为 `1` 即可自动扩展，无需显式循环。
- 列广播必须把一维向量显式转为 `(N, 1)`（推荐 `v.reshape(-1, 1)`）。
- `np.tile(arr, reps)` 参数为各轴重复次数；`reshape(-1, 1)` 中 `-1` 表示自动推导该轴长度。

---

<a id="l257"></a>
### L257. Function error checking and handling（函数输入校验、异常抛出与 try-except 慎用原则）

> 🎬 **课程直达**：[Udemy L257](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855964) ｜ 📂 **所属章节**：Section 30: Python intro: Flow control ｜ ⏱️ **时长**：17:42 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础 / 工程规范）

#### 📌 核心内容详解

1. **为什么必须做显式输入校验？**
   - Python 的运算符重载（Operator Overloading）有时会掩盖逻辑错误。例如乘法函数 `funfun(x, y)` 返回 `x * y`：若误传入 `funfun(2, 'hi')`，Python 不会报错，而是静默返回 `'hihi'`！这种“无声 Bug”比直接崩溃更危险。
2. **多类型检查与字符串转数值（练习）**
   - **元组多类型校验**：仅检查 `isinstance(x, int)` 会误伤合法的浮点数（如 `2.5` 甚至 `2.0`）。正确做法是将允许的类型打包为元组：`isinstance(x, (int, float))`。
   - **练习：智能兼容数字字符串（如 `'2'`）**：
     - 当 `x` 不是 `(int, float)` 时，进一步判断 `if isinstance(x, str) and x.isnumeric():`；
     - 若成立，将其转换为浮点 `x = float(x)` 并打印提示信息 `Note: converted x to float.`；
     - 否则通过 `raise Exception('Input x must be a number!')` 主动抛错。
3. **`try / except / else / finally` 异常捕获机制与完整执行顺序**
   - 当 `try:` 块中的某行代码报错时，Python 会**立即跳过 `try:` 块中该行之后的所有代码**，转而匹配并执行对应的 `except SpecificError:` 块，随后继续执行后续语句。
   - **完整四段执行顺序**：
     - `try:`：放可能触发异常的受保护代码；
     - `except SpecificError:`：仅在 `try` 抛出匹配异常时执行（**避免裸 `except:`**，因为裸 `except:` 会连 `KeyboardInterrupt`、`SystemExit` 等系统退出信号一起吞掉，导致按 `Ctrl+C` 都无法中止程序）；
     - `else:`：仅在 `try` **未抛出任何异常**时执行（适合放依赖 `try` 成功、但不希望被该 `except` 误捕的逻辑）；
     - `finally:`：**无论是否发生异常（甚至块内执行了 `return`）都会必定执行**，专用于关闭文件、释放显存/连接等清理工作。
   - **局部变量未绑定陷阱**：如果在 `try:` 中计算 `z = x**y` 失败，且 `except:` 中未给 `z` 赋默认值，函数末尾 `return z` 会触发 `UnboundLocalError: local variable 'z' referenced before assignment`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：使用 `isinstance(x, (int, float))` 同时校验整型与浮点型；用 `raise Exception(...)` 主动暴露非法输入，而不是任由错误值污染后续计算。

> 💡 **【科研与工程思维】**：Mike 给出极其宝贵的工程忠告——**尽量不要把 `try-except` 当作默认编程习惯！** 报错信息虽然刺眼，但它是发现 Bug 的生命线；滥用裸 `except:` 会吞掉真正的程序缺陷，让你在深度学习实验里跑完几小时才发现结果全是错的。优先使用前置条件校验 + `raise Exception`（快速失败原则 / Fail-Fast）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. `str.isnumeric()` 对纯正整数字符串（如 `'4546'`）返回 `True`，但对小数点 `'2.5'` 或负号 `'-3'` 会返回 `False`！在生产级解析浮点数字符串时，通常需要更精细的解析逻辑或针对 `ValueError` 的局部精确捕获。
> 2. Python 中 `bool` 是 `int` 的子类，`isinstance(True, (int, float))` 也会返回 `True`；若要严格排除布尔值，应额外判断 `not isinstance(x, bool)`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Flow control (Function error checking and handling)

# 1. 练习解答：支持 int/float 及数字字符串自动转换的防御性乘法函数
def funfun(x, y):
    # 检查并尝试转换输入 x
    if not isinstance(x, (int, float)):
        if isinstance(x, str) and x.isnumeric():
            x = float(x)
            print('Note: converted x to float.')
        else:
            raise Exception('Input x must be a number!')

    # 检查并尝试转换输入 y
    if not isinstance(y, (int, float)):
        if isinstance(y, str) and y.isnumeric():
            y = float(y)
            print('Note: converted y to float.')
        else:
            raise Exception('Input y must be a number!')

    return x * y

print(funfun(2.5, 3))    # 7.5
print(funfun('2', 3))    # Note: converted x to float. -> 6.0

# 2. try-except 示例（注意在 except 中给 z 赋默认值以防 UnboundLocalError）
def funfunfun(x, y):
    try:
        z = x**y
        print('Calculation succeeded!')
    except TypeError:
        print("Couldn't complete the mission.")
        z = 0
    return z

print(funfunfun(2, 4))       # 16
print(funfunfun(2, 'asdf'))  # Couldn't complete the mission. -> 0
```

#### ✅ 复习速记

- 同时检查多种类型：`isinstance(x, (int, float))`。
- 遵循 **Fail-Fast（快速失败）** 原则：优先前置校验并 `raise Exception`，切勿用宽泛的 `try-except` 掩盖代码 Bug。
- `try` 块中出错行之后的代码全部被跳过，须防后续 `return` 引用未定义变量。

---

<a id="l258"></a>
### L258. Printing and string interpolation（字符串格式化输出与序数词练习）

> 🎬 **课程直达**：[Udemy L258](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855976) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：17:18 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **Python 四种字符串拼接与插值方式对比**
   - **方式 1（`+` 号拼接）**：`'I would like to have ' + str(num) + ' ' + sng + '.'`——繁琐且极易漏写 `+` 号或忘记 `str()` 转换，仅适合单个简单变量。
   - **方式 2（`%` 占位符插值）**：`'I would like to have %g %s.' % (num, sng)`
     - `%s`：字符串（自动转文本）；`%g`：通用数值格式；`%i` / `%d`：截断为整数；
     - `%f`：定点浮点数，精细控制小数位与宽度，如 `%.2f`（保留 2 位小数，按 IEEE 754 银行家舍入即“四舍六入五成双”）、`%15.3f`（总宽 15 字符、保留 3 位小数）。
     - **深度学习实战价值**：打印模型 `Loss` 或图例 `Accuracy` 时，用 `%.2f` / `%.1f` 截断超长浮点数（如 `94.7%`），避免图表标题爆框。
   - **方式 3（`f-string`，现代 Python 最推荐）**：`f'I would like to have {num:.2f} {sng}.'`——引号前加 `f`，花括号内直接写变量名或表达式，冒号后接格式说明符 `:.2f`，直观简洁且运行最快。
   - **方式 4（`.format()` 方法）**：`'I would like to have {n} {s}.'.format(n=num, s=sng)`——略显冗长，但支持局部临时别名。
2. **核心实战练习：打印 26 个英文字母及其正确英文序数词**
   - 借助标准库 `import string; letters = string.ascii_lowercase` 快速获取 `'a'` 到 `'z'`。
   - 索引从 `0` 开始，因此显示位置为 `i + 1`。
   - **边界细节处理**：除了 `1st / 2nd / 3rd`（`i == 0, 1, 2`）外，第 21、22、23 个字母同样是 `21st / 22nd / 23rd`（`i == 20, 21, 22`），而 `11th / 12th / 13th` 仍以 `th` 结尾！通过 `if-elif-else` 精确映射后缀变量 `ordind`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：现代 Python / PyTorch 工程首选 **`f-string`**（如 `print(f'Epoch {epoch+1:3d} | Loss: {loss:.4f} | Acc: {acc:.2f}%')`），同时要能看懂课程源码中频繁出现的 `%g`、`%.2f` 旧式格式化语法。

> 💡 **【科研与工程思维】**：Mike 秉持务实的“结果导向编程观”——不必陷入网上关于哪种格式化“绝对禁止”的口水战，掌握多种语法以读懂他人代码，自己写代码时选用最顺手、最清晰的即可。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 写 `f-string` 时最常见低级失误是**忘记引号前面的字母 `f`**，导致花括号 `{num}` 被当作普通字面量直接打印出来；反过来，若确实需要在 `f-string` 或 `.format()` 中输出字面量花括号，需双写 `{{` / `}}` 转义。
> 2. Python 3.8+ 的 `f-string` 支持快捷调试语法 `f'{num=:.2f}'`（自动打印 `num=11.75`）；同时注意浮点格式化采用**银行家舍入**且受二进制浮点表示精度影响（如 `f'{2.675:.2f}'` 输出 `'2.67'` 而非 `'2.68'`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Printing and string interpolation)
import string

num = 11.7538
sng = 'cellar doors'

# 1. 四种字符串格式化方式对比
print('I would like to have ' + str(num) + ' ' + sng + '.')
print('I would like to have %.2f %s.' % (num, sng))
print(f'I would like to have {num:.2f} {sng}.')
print('I would like to have {n:.2f} {s}.'.format(n=num, s=sng))

# 2. 练习解答：输出 26 个英文字母及其规范英文序数词
letters = string.ascii_lowercase
for i in range(len(letters)):
    if i == 0 or i == 20:
        ordind = 'st'
    elif i == 1 or i == 21:
        ordind = 'nd'
    elif i == 2 or i == 22:
        ordind = 'rd'
    else:
        ordind = 'th'
    print(f'{letters[i]} is the {i + 1}{ordind} letter of the alphabet.')
```

#### ✅ 复习速记

- 精度控制：`%.2f` 与 f-string `{val:.2f}` 均保留两位小数（遵循 IEEE 754 银行家舍入）。
- `string.ascii_lowercase` 直接提供完整 26 个小写英文字母，避免手动敲写。
- 英文序数词注意 `1st/2nd/3rd`、`21st/22nd/23rd` 与 `11th/12th/13th` 的区别。

---

<a id="l259"></a>
### L259. Plotting dots and lines（Matplotlib 绘图入门：散点、折线、图例与波形）

> 🎬 **课程直达**：[Udemy L259](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855978) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：12:55 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数据可视化）

#### 📌 核心内容详解

1. **Matplotlib 核心导入与单点绘制陷阱**
   - 行业绝对惯例：`import matplotlib.pyplot as plt`（Mike 笑称很快就会成为你的肌肉记忆）。
   - **单点不可见陷阱**：直接写 `plt.plot(3, 4)` 画面看起来是空白的！因为 `plt.plot` 默认画折线，而 1 个点构不成线段。必须显式传入标记样式（Marker），如 `plt.plot(3, 4, 'o')` 才会显示圆点。
2. **格式字符串（Format String）速记**
   - 常用标记：`'o'`（圆点）、`'s'`（方形）、`'p'`（五边形）、`'^'`（上三角）；
   - 常用颜色：`'r'`（红）、`'b'`（蓝）、`'m'`（品红）、`'k'`（黑）；
   - 常用线型：`'-'`（实线）、`'--'`（虚线）、`':'`（点线）；
   - 可自由组合：`'ms-'` 表示品红色方形标记 + 实线连接，`'r^'` 表示红色三角散点。
3. **同图叠加 vs 分图显示（`plt.show()`）**
   - 在同一个单元格内多次调用 `plt.plot()` 默认叠加在同一坐标系中。
   - 调用 `plt.show()` 会**提交并封存当前图像**，之后的 `plt.plot()` 将自动开启一张全新的独立图表。
4. **图例（Legend）的两种添加方式**
   - **方式一（推荐，不易错位）**：在每个 `plt.plot(..., label='red triangle')` 中指定 `label`，最后**必须调用 `plt.legend()`** 才会渲染显示！
   - **方式二**：直接向 `plt.legend(['blue', 'red'])` 传入列表（严格按 `plt.plot` 调用顺序匹配，顺序写反会导致图例张冠李戴）。
5. **折线坐标组织与正弦波绘制**
   - `plt.plot(x_list, y_list)` 中第一个参数是所有点的 x 坐标序列，第二个参数是所有点的 y 坐标序列（而不是 `(x1, y1), (x2, y2)`）。
   - 连续函数绘图范式：`x = np.linspace(0, 3*np.pi, 101); y = np.sin(x); plt.plot(x, y)`。
6. **核心实战练习：用线段绘制你最喜欢的字母（Mike 的字母 `X`）**
   - 两条对角线段：`plt.plot([0, 1], [0, 1], 'm', linewidth=14)` 与 `plt.plot([0, 1], [1, 0], 'm', linewidth=14)`，并配合 `plt.axis('square')` 令纵横比相等。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：深度学习几乎每一节都要画 Loss 曲线、准确率曲线和特征分布图；务必牢记 `plt.plot(x, y, 'ro-', label='...')` + `plt.legend()` + `plt.show()` 这套标准三连。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 画单个坐标点一定要加 marker（如 `'o'`），否则图上什么都看不见。
> 2. 只在 `plt.plot()` 里写 `label='...'` 不会自动弹出图例，**必须补一句 `plt.legend()`**！
> 3. 优先使用 `label=` 参数而非 `plt.legend([...])` 手动传列表，防止调换绘图顺序后图例标签与曲线错配。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Plotting dots and lines)
import numpy as np
import matplotlib.pyplot as plt

# 1. 绘制带标记、颜色与图例的散点
plt.plot(3, 4, 'r^', label='red triangle')
plt.plot(2, 4.2, 'bo', label='blue dot')
plt.legend()
plt.show()

# 2. 绘制折线与自定义线型/标记
x = [0, 1, 3]
y = [0, 2, -1]
plt.plot(x, y, 'ms--')  # 品红方形标记 + 虚线
plt.show()

# 3. 绘制正弦波
x = np.linspace(0, 3 * np.pi, 101)
y = np.sin(x)
plt.plot(x, y, 'm:')
plt.show()

# 4. 练习解答：绘制紫色粗体字母 X（正方形纵横比）
plt.plot([0, 1], [0, 1], 'm', linewidth=14)
plt.plot([0, 1], [1, 0], 'm', linewidth=14)
plt.axis('square')
plt.show()
```

#### ✅ 复习速记

- `plt.plot(x, y, '颜色+标记+线型')` 支持如 `'bo-'`、`'rs--'` 等紧凑组合格式。
- `plt.show()` 结束当前画布并开启新图；`label=` 需配合 `plt.legend()` 才能显示。
- 绘制连续函数标准范式：`x = np.linspace(start, stop, N)` → `y = f(x)` → `plt.plot(x, y)`。

---

<a id="l260"></a>
### L260. Subplot geometry（多子图网格布局：subplots 与 ax.flatten() 迭代）

> 🎬 **课程直达**：[Udemy L260](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855986) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：16:10 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 数据可视化）

#### 📌 核心内容详解

1. **旧式 `plt.subplot(rows, cols, idx)` 的 1-based 索引陷阱**
   - 三个参数依次为：行数、列数、当前子图序号。
   - **反直觉之处**：Python 全生态几乎都是从 `0` 开始索引，唯独 `plt.subplot(1, 2, 1)` 沿袭 MATLAB 传统**从 `1` 开始编号**！因此 Mike 明确表示整门深度学习课**不再使用 `plt.subplot`**，仅作科普防踩坑。
2. **现代首选：`fig, ax = plt.subplots(rows, cols, figsize=(w, h))`**
   - 返回两个对象：`fig`（整张画布 Figure）和 `ax`（子图坐标轴 Axes 或 Axes 数组），完全遵循 Python 的 **0-based 索引**，灵活性极强。
   - **1 行或 1 列网格**（如 `1×2`）：`ax` 是一维数组，用 `ax[0].plot(...)`、`ax[1].plot(...)` 访问，且可对同一个 `ax[0]` 多次调用 `.plot()` 叠加多条曲线。
   - **二维网格**（如 `2×2`）：`ax` 是形状为 `(2, 2)` 的二维数组，必须用双下标 `ax[row, col].plot(...)` 访问（如 `ax[0, 0]`、`ax[0, 1]`、`ax[1, 0]`、`ax[1, 1]`）。
   - `figsize=(width, height)`：以元组形式控制整图宽高比例（单位英寸，实际视觉大小取决于屏幕缩放）。
   - `plt.tight_layout()`：自动调整各子图边距与间距，防止坐标轴刻度、标题文字互相重叠。
3. **核心实战练习：用 `for` 循环 + `ax.flatten()` 填充 `3×3` 子图网格**
   - NumPy 数组的 `.flatten()` 方法将二维矩阵按行优先（Row-wise）展平为一维向量。
   - 对 `3×3` 的 `ax` 调用 `ax.flatten()` 得到包含 9 个独立 `Axes` 对象的 1D 数组。
   - 直接迭代对象本身：`for a in ax.flatten(): a.plot(...)`——无需写双重 `for r ... for c ...` 嵌套循环！这种模式在深度学习课程中极高频用于批量对比多个超参数/模型的训练曲线。

```text
fig, ax = plt.subplots(3, 3, figsize=(7, 7))
ax (shape: 3×3)                     ax.flatten() (shape: 9,)
+--------+--------+--------+        +-----+-----+-----+-----+-----+
| ax[0,0]| ax[0,1]| ax[0,2]|  ===>  | a_0 | a_1 | a_2 | ... | a_8 |
| ax[1,0]| ax[1,1]| ax[1,2]|        +-----+-----+-----+-----+-----+
| ax[2,0]| ax[2,1]| ax[2,2]|         直接 for a in ax.flatten(): a.plot(...)
+--------+--------+--------+
```

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：深度学习可视化标配范式：`fig, ax = plt.subplots(nrows, ncols, figsize=(w, h))` + `for a in ax.flatten(): ...` + `plt.tight_layout()` + `plt.show()`。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 注意区分 `plt.subplot`（无 `s`，1-based）与 `plt.subplots`（有 `s`，0-based 返回 `(fig, ax)`）！
> 2. 当 `plt.subplots(1, 1)` 只建 1 个子图时，`ax` 是单个 `Axes` 对象而非数组，不能写 `ax[0]` 或 `ax.flatten()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Subplot geometry)
import numpy as np
import matplotlib.pyplot as plt

# 1. 1×2 子图示例（0-based 一维索引 + figsize）
x = np.arange(10)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(x, x**2, 'b', label='x^2')
ax[0].plot(x, x, 'k', label='x')
ax[0].legend()
ax[1].plot(x, np.sqrt(x), 'r', label='sqrt(x)')
ax[1].legend()
plt.tight_layout()
plt.show()

# 2. 练习解答：使用 ax.flatten() 在单层 for 循环中填充 3×3 子图网格
fig, ax = plt.subplots(3, 3, figsize=(7, 7))
for a in ax.flatten():
    a.plot(np.random.randn(3, 9))
plt.tight_layout()
plt.show()
```

#### ✅ 复习速记

- 优先使用 `fig, ax = plt.subplots(r, c, figsize=(w, h))`，摒弃 1-based 的 `plt.subplot`。
- `ax.flatten()` 将二维子图矩阵展平为一维，配合单层 `for` 循环高效批量绘图。
- 子图标签或刻度挤在一起时，调用 `plt.tight_layout()` 自动防重叠。

---

<a id="l261"></a>
### L261. Making the graphs look nicer（图表美化、坐标轴比例与 RGB 渐变曲线）

> 🎬 **课程直达**：[Udemy L261](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855988) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：18:48 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（数据可视化 / PyTorch实战）

#### 📌 核心内容详解

1. **基础美化元素（`plt.*` 状态机接口）**
   - 坐标轴标签与标题：`plt.xlabel('x')`、`plt.ylabel('y = f(x)')`、`plt.title('A really awesome plot')`。
   - 坐标轴范围软编码：`plt.xlim([x[0], x[-1]])` 消除左右多余留白，比写死 `[-3, 3]` 更健壮；同理 `plt.ylim([-10, 10])`。
2. **纵横比控制：`plt.axis('square')` vs `plt.gca().set_aspect()`**
   - **`plt.axis('square')` 的坑**：它不仅把画框变方，还会强行让 X 轴与 Y 轴的**数值跨度相等**（例如 X 原为 `[-3, 3]`、Y 为 `[-30, 30]` 时，它会篡改你设好的 `xlim`，把 X 轴也拉成跨度 60！）。
   - **`plt.gca().set_aspect(ratio)`**：`gca` = *Get Current Axis*，通过 `ratio` 精确控制 **Y 轴 1 个数据单位与 X 轴 1 个数据单位的物理长度比**（`dy / dx`，例如 `2` 表示 Y 轴单位长度是 X 轴的 2 倍，`1` 表示等比例，`'auto'` 为自动填充），不会篡改坐标轴上下限。
3. **Matplotlib 两大接口对比：状态机 `plt.*` vs 面向对象 `ax.*`（必背！）**
   - **状态机接口（`plt.plot` / `plt.xlabel`）** 隐式作用于“当前活跃子图（`gca()`）”，单图速画很方便，但在多子图或函数封装中容易误画到错误的子图；
   - **面向对象接口（`fig, ax = plt.subplots(...)`）** 显式绑定画布与坐标轴引用，**绝大多数属性设置方法都要加 `set_` 前缀**（唯独 `legend()` 不加），在大型工程与论文制图中更清晰可控：

| 功能 | `plt` 接口（单图） | `ax` 面向对象接口（多子图） |
| :--- | :--- | :--- |
| 绘制曲线 | `plt.plot(...)` | `ax.plot(...)` |
| 显示图例 | `plt.legend()` | `ax.legend()`（无 `set_`） |
| X/Y 轴标签 | `plt.xlabel(...)` / `plt.ylabel(...)` | `ax.set_xlabel(...)` / `ax.set_ylabel(...)` |
| 图表标题 | `plt.title(...)` | `ax.set_title(...)` |
| 坐标轴范围 | `plt.xlim([...])` / `plt.ylim([...])` | `ax.set_xlim([...])` / `ax.set_ylim([...])` |

4. **核心实战练习：RGB 自定义渐变色绘制 50 条幂函数族**
   - 观察目标图特征：最底部是一条水平直线 `y = 1`（即 `x⁰`），最顶部是一条对角直线 `y = x`（即 `x¹`），中间平滑过渡。
   - 核心代码：`x = np.linspace(0, 10, 100)`，对 `i in np.linspace(0, 1, 50)` 循环绘制 `plt.plot(x, x**i, color=[i/2, 0, i])`。
   - **任意颜色指定**：除了单字母缩写（`'r'`、`'b'`），可通过 `color=[R, G, B]`（三通道均取值 `[0, 1]`）生成任意自定义渐变色。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：牢记 `plt.xlabel` / `plt.title` / `plt.xlim` 迁移到多子图 `ax` 时必须改为 `ax.set_xlabel` / `ax.set_title` / `ax.set_xlim`，这是写 Matplotlib 多子图代码时最高频的语法切换点。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：设置 `plt.xlim([x[0], x[-1]])` 之后不要轻易叠加 `plt.axis('square')`，否则后者会覆盖你刚设好的坐标范围；需调高宽比请优先用 `figsize=(w, h)` 或 `set_aspect()`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Making the graphs look nicer)
import numpy as np
import matplotlib.pyplot as plt

# 1. 面向对象 ax 接口完整美化示例
x = np.linspace(-3, 3, 101)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, x,    label='y = x')
ax.plot(x, x**2, label='y = x^2')
ax.plot(x, x**3, label='y = x^3')

ax.legend()
ax.set_xlabel('x')
ax.set_ylabel('y = f(x)')
ax.set_title('A really awesome plot')
ax.set_xlim([x[0], x[-1]])  # 软编码消除左右留白
ax.set_ylim([-10, 10])
plt.show()

# 2. 练习解答：RGB 渐变色绘制 50 条幂函数族 y = x^i (i ∈ [0, 1])
x = np.linspace(0, 10, 100)
for i in np.linspace(0, 1, 50):
    plt.plot(x, x**i, color=[i / 2, 0, i])
plt.xlabel('x')
plt.ylabel('y = x^i')
plt.xlim([x[0], x[-1]])
plt.show()
```

#### ✅ 复习速记

- 多子图操作 `ax` 对象时，标签、标题、范围均需加 `set_` 前缀（如 `ax.set_title`），但 `ax.legend()` 无前缀。
- `color=[R, G, B]`（范围 `0~1`）可在循环中轻松绘制渐变色曲线族。
- `xlim([x[0], x[-1]])` 软编码坐标范围，干净消除图形两侧白边。

---

<a id="l262"></a>
### L262. Seaborn（统计可视化利器：Seaborn 与 Pandas 联动）

> 🎬 **课程直达**：[Udemy L262](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855992) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：11:08 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（数据可视化 / 数据探索 EDA）

#### 📌 核心内容详解

1. **Seaborn 的定位与生态配合**
   - `import seaborn as sns`：建立在 Matplotlib 之上的高级统计绘图库，与 `pandas.DataFrame` 天作之合。
   - 将矩阵 `D`（`200×2`，第一列为带噪声线性递增序列，第二列为第一列的平方加噪声）包装成 `df = pd.DataFrame(data=D, columns=['var1', 'var2'])` 后，Seaborn 可直接按列名绘图并**自动生成坐标轴标签**。
2. **三大高频统计图函数**
   - **联合分布图 `sns.jointplot()`**：同时展示二维散点分布 + X/Y 轴边缘直方图（Marginal Histograms）。传入 `kind='kde'`（Kernel Density Estimation，核密度估计）可绘制平滑的概率密度等高线与边缘密度曲线，支持 `color='purple'` 自定义主色。
   - **多维映射散点图 `sns.scatterplot()`**：借助 `hue` 参数把第三个变量映射为点的颜色（实现 2D 平面表达 3D 信息），配合 `palette='Spectral'` 切换色板、`legend=False` 隐藏无意义的连续图例。
   - **练习：线性回归图 `sns.regplot()`**：在散点图上自动拟合最佳线性回归直线及置信区间带，并可直观看出线性模型对二次曲线数据的欠拟合（Underfitting）。
3. **Warning（警告）与 Error（错误）的本质区别**
   - **Error**：代码有错误，程序立即中断，必须修复。
   - **Warning**（如未来版本弃用提示）：代码已正常执行出结果，仅提醒未来 API 行为可能变动，当前无需恐慌。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：深度学习建模前的探索性数据分析（EDA）极常使用 `sns.jointplot`、`sns.scatterplot(hue=...)`、`sns.regplot` 和 `sns.heatmap`，可一眼看清特征分布、相关性与异常值。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：新版 Seaborn（v0.12+）要求位置参数尽量改用**关键字参数显式传参**（如 `sns.jointplot(x='var1', y='var2', data=df)`、`sns.regplot(x='var1', y='var2', data=df)`），否则可能触发 `TypeError` 或 `FutureWarning`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Seaborn)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 构造含噪二次关系数据集并转为 DataFrame
n = 200
D = np.zeros((n, 2))
D[:, 0] = np.linspace(0, 10, n) + np.random.randn(n)
D[:, 1] = D[:, 0]**2 + np.random.randn(n) * 10
df = pd.DataFrame(data=D, columns=['var1', 'var2'])

# 2. 联合分布图（KDE 核密度估计）
sns.jointplot(x=df.columns[0], y=df.columns[1], data=df, kind='kde', color='purple')
plt.show()

# 3. 3 变量映射散点图（hue 编码颜色 + Spectral 色板）
x  = np.linspace(-1, 1, 200)
y1 = x**2
y2 = np.sin(3 * x)
y3 = np.exp(-10 * x**2)
sns.scatterplot(x=y1, y=y2, hue=y3, legend=False, palette='Spectral')
plt.show()

# 4. 练习解答：使用 sns.regplot 绘制线性回归拟合图
sns.regplot(x=df.columns[0], y=df.columns[1], data=df, color='green')
plt.title(f'Regression of {df.columns[1]} on {df.columns[0]}')
plt.show()
```

#### ✅ 复习速记

- Seaborn 与 `pandas.DataFrame` 联动可自动提取列名作为 X/Y 轴标签。
- `sns.jointplot(..., kind='kde')` 看联合与边缘概率密度；`sns.scatterplot(..., hue=z)` 用颜色表达第三维变量；`sns.regplot` 绘制线性回归拟合。
- Warning 不阻断运行，Error 必须修复。

---

<a id="l263"></a>
### L263. Images（矩阵与图像可视化、坐标轴翻转与希尔伯特矩阵热力图）

> 🎬 **课程直达**：[Udemy L263](https://www.udemy.com/course/deeplearning_x/learn/lecture/27856002) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：17:59 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / CNN 视觉基础）

#### 📌 核心内容详解

1. **图像的数学本质与 `plt.imshow()`**
   - **灰度图像在计算机中本质上就是一个二维数值矩阵**（每个元素值代表对应像素的亮度强度：值越小越暗，值越大越亮），这是后续学习 CNN（卷积神经网络）最核心的直觉基础。
   - 使用 `plt.imshow(M)` 将矩阵数值映射为颜色块，配合 `plt.colorbar()` 显示数值到颜色的标尺。
2. **在图像格子里叠加文字：`plt.text()` 的 `(x, y)` vs `(row, col)` 坐标翻转大坑！**
   - 矩阵索引是 `M[row, col]`（即 `M[i, j]`，`i` 为行、`j` 为列）；
   - 但 `plt.text(x, y, s)` 的前两个参数是笛卡尔坐标 `(x, y)`，在图像中 **X 轴对应列号 `j`，Y 轴对应行号 `i`**！
   - 因此必须在双重循环中写成 `plt.text(j, i, str(M[i, j]), fontsize=20, horizontalalignment='center', verticalalignment='center')`（**坐标 `(j, i)` 与矩阵取值 `[i, j]` 恰好互换**！）。
3. **加载网络真实图像与对比度增强（爱因斯坦吐舌照）**
   - 从库中精确导入单个函数：`from imageio import imread`（新版 `imageio.v2`），直接传图片 URL 读取为 NumPy 2D 矩阵 `img = imread(url)`。
   - **像素直方图**：`plt.hist(img.flatten())` 查看像素强度分布（可见暗像素与亮像素呈双峰分布）。
   - **灰度色图与对比度裁剪**：`plt.imshow(img, cmap='gray', vmin=50, vmax=200)`——所有 `< 50` 的像素统一截断为纯黑，`> 200` 的统一截断为纯白，显著提升视觉对比度；配合 `plt.xticks([])` 或 `plt.axis('off')` 隐藏无关刻度框。
4. **核心实战练习：10×10 希尔伯特矩阵（Hilbert Matrix）与 0-based 除零陷阱**
   - **数学定义（1-based 索引）**：`Hᵢⱼ = 1 / (i + j - 1)`，其中 `i, j ∈ {1, 2, ..., N}`。
   - **直接翻译的除零报错**：Python 的 `range(N)` 从 `0` 开始，当 `i = 0, j = 1` 时 `i + j - 1 = 0`，直接触发 `ZeroDivisionError`！
   - **等价化简**：把数学下标 `(i+1)` 和 `(j+1)` 代入公式：`1 / ((i + 1) + (j + 1) - 1) = 1 / (i + j + 1)`。
   - 用 `sns.heatmap(H, vmax=0.4)` 绘制热力图，调低 `vmax` 防止左上角最大值 `1.0` 压缩其余小数值的色彩层次。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：牢记图像坐标系与矩阵索引的对应关系——**行 `i` = Y 轴（纵向向下），列 `j` = X 轴（横向向右）**；因此 `plt.text(j, i, M[i, j])` 必须交换 `i` 与 `j`。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 将数学论文公式（通常 1-based，从 `1` 到 `N`）翻译为 Python/PyTorch 代码（0-based，从 `0` 到 `N-1`）时，务必检查分母与边界偏移，严防 Off-by-One 错误或除零崩溃！
> 2. 展示 CNN 卷积核权重、注意力热力图（Attention Map）或混淆矩阵（Confusion Matrix）时，善用 `vmin`/`vmax` 裁剪极端值，否则热力图会一片漆黑看不清细节。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Images)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imageio.v2 import imread  # 现代 imageio 推荐写法

# 1. 矩阵可视化 + 格子中心叠加数值（注意 plt.text 坐标为 (j, i)！）
m, n = 3, 5
M = np.random.randint(10, size=(m, n))

plt.imshow(M)
for i in range(m):
    for j in range(n):
        plt.text(j, i, str(M[i, j]),
                 fontsize=20,
                 horizontalalignment='center',
                 verticalalignment='center')
plt.colorbar()
plt.show()

# 2. 练习解答：构造 10×10 希尔伯特矩阵并用 Seaborn 绘制热力图
N = 10
H = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        # 数学 1-based 为 1/(i+j-1)，转为 Python 0-based 即 1/(i+j+1)
        H[i, j] = 1 / (i + j + 1)

sns.heatmap(H, vmax=0.4)
plt.title('10x10 Hilbert Matrix')
plt.show()
```

#### ✅ 复习速记

- 灰度图即 2D 数值矩阵，用 `plt.imshow(img, cmap='gray', vmin=..., vmax=...)` 控制灰度与对比度。
- `plt.text(j, i, val)` 对应矩阵 `M[i, j]`（X 轴是列 `j`，Y 轴是行 `i`）。
- 数学公式 1-based 转 Python 0-based：希尔伯特矩阵 `1/(i+j-1)` → `1/(i+j+1)`。

---

<a id="l264"></a>
### L264. Export plots in low and high resolution（高清矢量图渲染与图表导出下载）

> 🎬 **课程直达**：[Udemy L264](https://www.udemy.com/course/deeplearning_x/learn/lecture/27856006) ｜ 📂 **所属章节**：Section 31: Python intro: Text and plots ｜ ⏱️ **时长**：07:58 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（科研论文制图 / Colab 必备）

#### 📌 核心内容详解

1. **像素位图（Raster） vs 矢量图（Vector）**
   - Matplotlib 在 Notebook 中默认输出 PNG/JPEG 位图，放大后会出现明显锯齿和模糊（Pixelated）。
   - 切换为 **SVG（Scalable Vector Graphics）** 矢量格式后，无论放大多少倍，线条和文字都锐利清晰，非常适合科研报告与论文插图。
2. **开启 Notebook 高清 SVG 矢量渲染**
   - 课程原版写法（放在顶部导入 Cell）：

```python
from IPython import display
display.set_matplotlib_formats('svg')
```

   - **大小写高频踩坑**：模块名 `IPython` 中 **`I` 和 `P` 均为大写**，其余小写（无数学生因拼成 `Ipython` 或 `ipython` 报错）。
3. **保存图表到本地文件与 Colab 下载**
   - 使用 `plt.savefig('test.png')` 保存位图，或直接改后缀为 `plt.savefig('test.pdf')` 导出无限缩放的高清矢量 PDF（科研论文 LaTeX 插图首选格式）。
   - **最关键的执行顺序铁律**：`plt.savefig(...)` **必须写在 `plt.show()` 之前**！因为 `plt.show()` 执行后会清空并关闭当前画布，写在它后面导出的只是一张全白空白图！
   - 在 Google Colab 云端环境中，保存的文件位于远程服务器磁盘，可通过 `from google.colab import files; files.download('test.pdf')` 编程自动触发浏览器下载到本机。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**永远先 `plt.savefig('fig.pdf')`，再 `plt.show()`**！导出科研论文图表优先选 `.pdf` 或 `.svg` 矢量格式，或在导出 `.png` 时显式指定高分辨率 `dpi=300`。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. 现代 IPython（8.x+）已弃用 `display.set_matplotlib_formats('svg')`，如遇报错或弃用警告，请改用官方现代写法：
>    `import matplotlib_inline.backend_inline`
>    `matplotlib_inline.backend_inline.set_matplotlib_formats('svg')`
> 2. `from google.colab import files` 仅在 Google Colab 环境下可用；本地 Jupyter Notebook / VS Code 直接去当前工作目录读取 `plt.savefig()` 生成的文件即可。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方 Notebook: Python intro - Text and plots (Export plots in low and high resolution)
import numpy as np
import matplotlib.pyplot as plt

# 1. 开启高清 SVG 矢量图渲染（现代 IPython 兼容写法）
import matplotlib_inline.backend_inline
matplotlib_inline.backend_inline.set_matplotlib_formats('svg')
# 注：课程原版旧写法为:
# from IPython import display
# display.set_matplotlib_formats('svg')

# 2. 绘图并同时导出 PNG 与高清矢量 PDF
x  = np.linspace(0.5, 5, 10)
y1 = np.log(x)
y2 = 2 - np.sqrt(x)

plt.plot(x, y1, 'bo-', label='log')
plt.plot(x, y2, 'rs-', label='sqrt')
plt.legend()

# 关键：savefig 必须在 plt.show() 之前调用，否则会保存空白图！
plt.savefig('test.png', dpi=300)
plt.savefig('test.pdf')
plt.show()

# 3. Google Colab 环境下自动下载到本地（本地 Jupyter 无需此段）
# from google.colab import files
# files.download('test.pdf')
```

#### ✅ 复习速记

- `plt.savefig('xxx.pdf')` 必须放在 `plt.show()` **之前**，否则导出全白图像。
- SVG / PDF 是无损矢量图，PNG / JPEG 是像素位图；学术论文优先导出 `.pdf`。
- `IPython` 的 `I` 和 `P` 均大写；新版环境推荐用 `matplotlib_inline.backend_inline.set_matplotlib_formats('svg')`。

---

<a id="l265"></a>
### L265. Bonus content（课程彩蛋与进阶学习资源）

> 🎬 **课程直达**：[Udemy L265](https://www.udemy.com/course/deeplearning_x/learn/lecture/27912086) ｜ 📂 **所属章节**：Section 32: Bonus section ｜ ⏱️ **时长**：00:26 ｜ 🏷️ **重要程度**：⭐（课程彩蛋 / 进阶延伸）

#### 📌 核心内容详解

1. **课时性质说明**
   - 本节为全课程最后一节（Section 32: Bonus section），属于**非视频图文（Article）彩蛋课时**，无配套代码或数学推导。
2. **核心内容与用途**
   - 汇总 Mike X Cohen 的系列进阶课程与优惠信息（涵盖线性代数、微积分、信号处理、时间序列分析、科学计算与数学基础等，帮助学员补齐深度学习背后的硬核数学功底），并附有持续深入学习 PyTorch 与深度学习的个人建议与社区资源链接。
   - 至此，全书从深度学习核心理论、PyTorch 实战架构到 Python 零基础附录的全部课时（L1–L265）圆满收官！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：Mike 贯穿全课的核心教学哲学——**不要把深度学习当成只会调包的黑盒，而是通过亲手写小规模对照实验、绘制中间张量与梯度分布、做超参数扫描，真正建立对神经网络的直觉与掌控力**。

#### 💻 官方 PyTorch / Python 核心代码

- 本节为非视频图文彩蛋课时，无配套代码。

#### ✅ 复习速记

- 学完本课程后，建议结合真实数据集独立复现论文模型，并用对照实验（Ablation Study）持续打磨深度学习直觉。


---

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 15 章](./15_第15章_Python零基础入门_数据类型与函数.md)

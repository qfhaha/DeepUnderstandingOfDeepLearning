# 第 15 章：Python 零基础入门（数据类型、切片与函数）

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 14 章](./14_第14章_深度学习伦理与进阶路线.md) ｜ [➡️ 下一章：第 16 章](./16_第16章_Python流程控制文本绘图与彩蛋.md)

> 📖 **所属课程**：[Mike X Cohen《A Deep Understanding of Deep Learning (with Python intro)》](https://www.udemy.com/course/deeplearning_x/)  
> 📌 **本章范围**：`L230` – `L247`（共 **18 节**） ｜ ⏱️ **累计时长**：3 小时 46 分 27 秒 ｜ 💻 **统计**：17 段 PyTorch/Python 代码 + 4 张架构/张量图示  
> 📂 **对应原课章节**：Section 27: Python intro: Data types；Section 28: Python intro: Indexing, slicing；Section 29: Python intro: Functions  
> 🎯 **本章主线**：Sec 27–29：变量、List/Tuple/Dict/Set、索引与切片、自定义函数、作用域、Lambda 与面向对象基础

---

## 📑 本章课时导航

- [L230. How to learn from the Python tutorial（如何高效学习本 Python 教程）](#l230) `(03:25)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855864)
- [L231. Variables（变量与基础数据类型）](#l231) `(18:14)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855866)
- [L232. Math and printing（数学运算、运算符重载与用户输入）](#l232) `(18:31)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855868)
- [L233. Lists (1 of 2)（列表基础、运算符重载与常用方法）](#l233) `(13:31)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855874)
- [L234. Lists (2 of 2)（列表进阶操作、文档查看与报错解读）](#l234) `(09:29)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855876)
- [L235. Tuples（元组与可变性概念）](#l235) `(07:40)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855878)
- [L236. Booleans（布尔类型、比较运算与逻辑组合）](#l236) `(18:19)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855882)
- [L237. Dictionaries（字典：键值对映射与常用方法）](#l237) `(11:51)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855884)
- [L238. Indexing（索引：0 起始计数、负索引与嵌套访问）](#l238) `(12:30)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855888)
- [L239. Slicing（切片语法、降采样与序列反转）](#l239) `(11:45)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855890)
- [L240. Inputs and outputs（函数的输入、输出与调用规范）](#l240) `(07:01)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855900)
- [L241. Python libraries (numpy)（科学计算基石 NumPy 与原地/非原地操作）](#l241) `(14:20)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855906)
- [L242. Python libraries (pandas)（表格数据处理库 Pandas 与警告/错误辨析）](#l242) `(13:57)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855910)
- [L243. Getting help on functions（函数文档查询与源码检视技巧）](#l243) `(07:36)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855914)
- [L244. Creating functions（自定义函数、Lambda 表达式与数值溢出初探）](#l244) `(20:27)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855918)
- [L245. Global and local variable scopes（全局与局部作用域及抽样变异性）](#l245) `(13:20)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855924)
- [L246. Copies and referents of variables（变量引用、浅拷贝与深拷贝 `deepcopy`）](#l246) `(05:45)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855926)
- [L247. Classes and object-oriented programming（类、面向对象编程与梯度消失/爆炸初体验）](#l247) `(18:46)` · [Udemy 原课](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855928)

---

<a id="l230"></a>
### L230. How to learn from the Python tutorial（如何高效学习本 Python 教程）

> 🎬 **课程直达**：[Udemy L230](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855864) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：03:25 ｜ 🏷️ **重要程度**：⭐⭐（Python基础）

#### 📌 核心内容详解

1. **教程定位与受众**：
   - 本课程的 Python 入门章节（Section 27–30）面向**零基础初学者**，或从 MATLAB、C、Java 等其他语言迁移到 Python 的学习者，提供一套温和但严谨的 Python 编程导论。
   - 每个视频约 5–10 分钟，围绕一个核心概念展开讲解并配以大量示例；几乎每节末尾都附带一道 **Coding Exercise（编程练习）**，难度设计为「略有挑战但不过于艰深」，旨在强化动手能力。
2. **学习方式与资源说明**：
   - 本 Python 入门部分**无独立可下载的 Notebook 或数据文件**，Mike 明确建议学习者直接打开 Google Colab，边看视频边逐行手敲代码（Code-along），并在练习环节暂停视频独立思考。
3. **与 Mike 另一门 Python 课程的关系**：
   - 本部分内容与 Mike 的独立课程《Master Python programming by solving scientific projects》第一章高度相似，但并非完全照搬——Mike 专门为深度学习课程**重新录制并精简优化**了全部内容，聚焦后续 PyTorch 深度学习实战真正需要的语法与思维。
   - 两门课程相互独立，互不为先修条件；若已学过其科学计算 Python 课程，可直接跳过本模块，反之亦然。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：编程能力的提升无法仅靠「看懂」实现。Mike 强调在每节末尾的练习处**主动暂停视频**、独立编写并调试代码，再对照官方解法。这种「先预测/先尝试 → 再验证」的闭环同样适用于后续深度学习的超参数实验。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：若已有扎实 Python 基础，可快速浏览本章节，重点关注 **L241（NumPy 原地与非原地操作）**、**L245（全局与局部作用域）**、**L246（引用与深拷贝 `deepcopy`）** 及 **L247（面向对象 `class` 与 `self`）**，这四节直接对应 PyTorch 模型定义、权重快照保存与梯度更新的核心机制。

#### 💻 官方 PyTorch / Python 核心代码

本节为纯导学介绍，无代码演示。建议直接打开 [Google Colab](https://colab.research.google.com/) 新建空白 Notebook，准备跟随 L231 开始手敲代码。

#### ✅ 复习速记

- 本 Python 入门模块无配套下载文件，核心学习法是**打开 Colab 同步手敲 + 暂停独立完成课后练习**。
- 后续深度学习中最依赖的 Python 基石包括：数据类型转换、列表/字典操作、切片、NumPy 数组、函数作用域、深拷贝与面向对象编程（OOP）。

---

<a id="l231"></a>
### L231. Variables（变量与基础数据类型）

> 🎬 **课程直达**：[Udemy L231](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855866) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：18:14 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **Google Colab 基础操作与快捷键**：
   - 访问 `colab.research.google.com` → 点击 `New Notebook` 创建空白笔记本 → 点击右上角 **Connect** 连接云端 Python 运行环境（出现绿色对勾表示内核就绪）。
   - **单元格（Code Cell）组织规范**：像写文章分段一样，一个代码单元承载一个独立逻辑想法。
   - **常用快捷键**：
     - `Ctrl + Enter`：运行当前单元格；
     - `Alt + Enter`：运行当前单元格并在下方插入新单元格。
2. **变量赋值、输出与注释**：
   - **代码必须执行才生效**：仅在单元格中写下 `a = 4` 而不运行，在下一单元格调用 `a` 会抛出 `NameError: name 'a' is not defined`。
   - **Notebook 输出规则**：单元格默认**只显示最后一行表达式的结果**；若需查看中间变量，必须显式调用 `print()` 函数。
   - **注释（Comments）**：使用 `#` 开头（可独占一行或置于代码行尾），Python 解释器会忽略 `#` 之后的所有内容，用于提高代码可读性。
3. **基础数据类型（Data Types）与 `type()`**：
   - `int`（整数，如 `7`）与 `float`（浮点数/双精度小数，如 `7.0`）：人类视角下数值相等，但计算机底层表示不同，在索引和计数场景中 Python 严格要求 `int`。
   - `str`（字符串）：支持单引号 `'...'` 与双引号 `"..."`，二者功能等价，并存的原因是允许**引号嵌套**（如 `"My name is 'Mike'"`），避免语法冲突。
4. **变量命名规范与工作区检视**：
   - **合法规则**：可包含大小写字母、数字和下划线 `_`，但**不能以数字开头**，不能包含空格或 `!`、`@` 等其他非字母数字字符，也不能使用 Python 保留关键字（如 `not`）。
   - **代码美学**：避免无意义的单字母变量名（改用 `filterOrder`、`user_name`、`param4modelA` 等语义化命名），并可通过适当空格将等号 `=` 纵向对齐以提升可读性。
   - **魔法命令 `%whos`**：在 Colab/Jupyter 中运行 `%whos` 可一览当前工作区所有已定义变量的名称、类型（Type）及值/元信息（Data/Info）。
5. **多重赋值（Multiple Assignment）与动态类型覆写**：
   - 支持单行逗号分隔赋值 `varA, varB = 3, 'test'`，但 Mike 提醒过长的多重赋值容易引发阅读混淆，建议仅在极简场景下使用。
   - **课后练习核心结论（动态类型特性）**：Python 允许随时**覆写已有变量**，既可赋以同类型新值，也可直接更改为完全不同的数据类型（如 `int` → `float` → `str`）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：Python 是**动态类型语言（Dynamically Typed）**，变量无需提前声明类型，且可以随时被重新赋值为任意类型。`type(x)` 用于检查单个变量类型，`%whos` 用于盘点整个 Notebook 工作区状态。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **`int` vs `float` 陷阱**：哪怕数值是 `7.0`，其类型仍是 `float`，将其直接用于列表索引、循环次数或张量维度（如 `torch.zeros(7.0)`）会直接触发 `TypeError`。
> 2. **Notebook 执行顺序坑**：仅修改了定义变量的单元格却忘记重新按 `Ctrl + Enter` 执行，会导致下游代码继续使用内存中的旧变量值（Stale State），这是 Colab 调试中最高频的隐蔽 Bug 之一。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L231 Variables (无独立 Notebook，按课程讲解完整还原)

# 1. 变量赋值与 print 输出
a = 4
b = 5
print(a)        # 显式打印中间结果
b               # 单元格最后一行自动输出

# 2. 注释与基础数据类型检查
c = 7           # int（整数）
d = 7.0         # float（浮点数）
e = 'hello'     # str（单引号字符串）
f = "My name is 'Mike'"  # 双引号嵌套单引号

print(type(c))  # <class 'int'>
print(type(d))  # <class 'float'>
print(type(e))  # <class 'str'>

# 3. 语义化命名与等号对齐风格
filterOrder  = 18
user_name    = 'Mike'
param4modelA = 43.2

# 4. 查看工作区所有变量（Jupyter/Colab 魔法命令）
# %whos

# 5. 多重赋值
varA, varB = 3, 'test'
print(varA)
print(varB)

# 6. 课后练习：验证 Python 是否允许同类型/跨类型覆写变量
varA = 8.4            # int -> float
print(varA, type(varA))  # 8.4 <class 'float'>
varA = 'now a string' # float -> str
print(varA, type(varA))  # now a string <class 'str'>
```

#### ✅ 复习速记

- 牢记 `int`（`7`）与 `float`（`7.0`）的区别，索引和计数只能用 `int`。
- Notebook 单元格默认只输出最后一行；中间结果需用 `print()`，全局状态用 `%whos` 排查。
- Python 变量支持动态类型覆写，命名禁止数字开头与特殊字符（下划线 `_` 除外）。

---

<a id="l232"></a>
### L232. Math and printing（数学运算、运算符重载与用户输入）

> 🎬 **课程直达**：[Udemy L232](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855868) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：18:31 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **浮点数算术误差（Floating-Point Algebra）**：
   - 计算 `4.3 + 7 - 7` 时，Python 可能输出 `4.300000000000001` 而非精确的 `4.3`。
   - **本质原因**：计算机使用有限精度二进制表示小数，执行的并非纯数学实数代数而是浮点代数，因此常出现 `10⁻¹⁵` 量级的极小舍入误差（Rounding Error），通常可视作 `0`。
2. **四则运算、续行符与幂运算优先级**：
   - **正斜杠 `/` vs 反斜杠 `\`**：`/` 表示除法（如 `4 / 3`）；`\` 是**代码续行符**，用于将一行过长的代码拆分为多行文本书写。
   - **乘方运算符与运算优先级**：`*` 是乘法，`**` 是乘方（如 `3**2 = 9`）。计算开方时必须加括号控制优先级：`9**(1/2)` 返回 `3.0`，而漏写括号的 `9**1/2` 会被解释为 `(9**1) / 2 = 4.5`。
3. **运算符重载（Overloading）**：
   - 同一运算符在不同数据类型上表现不同行为：
     - `str + str`：字符串拼接（Concatenation），如 `'Mike' + ' ' + 'Cohen'`；
     - `str * int`：字符串重复（Repetition），如 `'Mike' * 3` 返回 `'MikeMikeMike'`；
     - **非法组合**：`str - str`、`str * float` 或 `str + int` 均会抛出 `TypeError`。
4. **混合类型打印与类型转换**：
   - 使用 `+` 拼接字符串与数值时，必须先用 `str()` 将数值转为字符串，例如 `str(x) + ' + ' + str(y) + ' = ' + str(x + y)`。
5. **用户输入 `input()` 与函数嵌套**：
   - `input('prompt')` 接收键盘输入，但**返回值永远是 `str` 类型**。
   - 若需参与数学运算，必须通过 `float()` 或 `int()` 转换，且推荐直接**嵌套调用**：`ans = float(input('Give me a number: '))`。
6. **课后练习：勾股定理计算器（Pythagorean Theorem）**：
   - 输入直角边 `sideA`、`sideB`，利用公式 `c = √(a² + b²) = (a**2 + b**2)**(1/2)` 计算并打印斜边长度，使用已知勾股数 `(3, 4, 5)` 进行正确性验证。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：理解 **运算符重载（Overloading）** 是读懂 Python/NumPy/PyTorch 代码的关键——`+` 在数字上是加法、在字符串和列表上是拼接、在张量上是逐元素相加（Element-wise Addition）。

> 💡 **【科研与工程思维】**：Mike 在验证勾股定理代码时特意选用 `3, 4 → 5` 这组已知解析解的 **Sanity Check（合理性检验）**，并当场发现了漏开平方根的 Bug。在深度学习中，编写自定义 Loss 或层时，也应先用小规模已知解析解测试，再上大规模数据。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **浮点精度判等陷阱**：切勿在深度网络测试中用 `a == b` 直接判断两个浮点数是否严格相等，应使用 `np.isclose()` 或 `torch.allclose()`。
> 2. **幂运算优先级**：编写均方根误差 RMSE 或余弦相似度时，开方务必写 `**(1/2)` 或 `**0.5`（更推荐 `np.sqrt()` / `torch.sqrt()`），切勿遗漏括号。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L232 Math and printing (无独立 Notebook，按课程讲解完整还原)

# 1. 浮点算术精度演示
x = 7
y = 4.3
print(y + x - 7)  # 可能输出 4.300000000000001（浮点舍入误差）

# 2. 续行符 \ 与乘方优先级
total = 4 \
        + 3
print(total)      # 7
print(9**1/2)     # 4.5（先算 9**1，再除以 2）
print(9**(1/2))   # 3.0（正确的平方根）

# 3. 运算符重载（Overloading）与混合类型拼接
firstName = 'Mike'
lastName  = 'Cohen'
fullName  = firstName + ' ' + lastName
print(fullName)        # Mike Cohen
print(firstName * 3)   # MikeMikeMike

# 使用 str() 拼接数值与字符串
print(str(x) + ' + ' + str(y) + ' = ' + str(x + y))

# 4. 课后练习：勾股定理计算斜边长度
sideA = float(input('Length of side a: '))
sideB = float(input('Length of side b: '))
sideC = (sideA**2 + sideB**2)**(1/2)

print()  # 输出空行提升可读性
print('The length of side c is ' + str(sideC))
```

#### ✅ 复习速记

- 浮点数存在极小舍入误差；`/` 是除法，`\` 是续行符，`**` 是乘方且优先级高于 `/`。
- `input()` 返回值恒为 `str`，参与数值计算前必须用 `float()` 或 `int()` 转换。
- `+` 和 `*` 在字符串上分别重载为**拼接**与**整数倍重复**。

---

<a id="l233"></a>
### L233. Lists (1 of 2)（列表基础、运算符重载与常用方法）

> 🎬 **课程直达**：[Udemy L233](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855874) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：13:31 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **列表（List）的定义与异构嵌套特性**：
   - 使用**方括号 `[]`** 括起、元素间用**逗号 `,`** 分隔（不同括号对应不同数据结构，不可混用）。
   - **支持混合类型（Heterogeneous）**：同一个列表可同时容纳 `int`、`float`、`str`，甚至可以**嵌套列表（Nested List）** 形成层级结构。
   - **括号内隐式换行**：在 `[]`、`()`、`{}` 内部可直接按回车键纵向排版并添加逐行注释，**无需**使用反斜杠 `\` 续行。
2. **成员检测运算符 `in` / `not in`**：
   - `4 in aList` 返回布尔值 `True`/`False`，用于快速检索大型列表中是否包含目标元素；`40 not in aList` 取其逻辑反。
3. **列表的运算符重载**：
   - `aList + strList`：将两个列表**拼接**为一个更长的列表。
   - `aList * 3`：**将整个列表重复 3 次**，而**不是**将列表中的每个数字乘以 3（这是纯 Python 列表与 NumPy 数组/PyTorch 张量最核心的区别之一！）。
4. **方法（Method）vs 函数（Function）**：
   - 函数写法为 `func(obj)`（如 `print(aList)`、`type(aList)`）；方法绑定在特定对象类上，采用**点号语法** `obj.method(...)`。
   - `aList.append(-100)`：在列表末尾追加单个元素，且会**原地修改（In-place）** 原列表（重复执行单元格会不断追加）。
   - `aList.sort()`：默认按数值升序**原地排序**。
   - **课后练习**：通过查阅或尝试，使用 `aList.count(-100)` 统计指定元素在列表中出现的次数（若元素不存在则返回 `0`）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：`list * 3` 做的是**元素序列重复**而非逐元素数乘！如果想要 `[1, 2, 3] × 3 = [3, 6, 9]` 的向量数乘效果，必须转换为 NumPy 数组或 PyTorch 张量。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **Colab 重复运行单元格陷阱**：由于 `aList.append(-100)` 直接修改内存中的原列表，在 Colab 中反复按 `Ctrl + Enter` 运行同一单元格会导致列表越来越长（如每轮训练记录 `losses.append(...)` 时若忘记在训练前重新初始化 `losses = []`，绘图曲线会叠加历史数据）。
> 2. **清理冗长输出**：若不小心打印了超长列表（如 `strList * 30`），可点击 Colab 输出区域左上角的 `×` 按钮清空输出，不影响代码本身。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L233 Lists (1 of 2) (无独立 Notebook，按课程讲解完整还原)

# 1. 创建同构、异构与嵌套列表（支持括号内纵向排版与注释）
aList   = [0, 1, 2, 3, 4, 5]
strList = ['hi', 'my', 'name', 'is', 'Mike']
mixList = [8, 5.01, 'test', 50.1]

listList = [
    1, 2, 3,              # 整数元素
    'hi', 'bye',          # 字符串元素
    [0.51, 1/4, 'i'],     # 嵌套子列表
    10, 20
]
print(type(aList))        # <class 'list'>

# 2. 成员检测：in 与 not in
print(4 in aList)         # True
print(40 in aList)        # False
print(40 not in aList)    # True

# 3. 列表运算符重载
print(aList + strList)    # 列表拼接
print(aList * 3)          # 列表重复 3 次（非逐元素乘 3！）

# 4. 列表常用原地方法：append / sort / count
print('Before append:', aList)
aList.append(-100)
aList.append(-100)
print('After append:', aList)

aList.sort()
print('After sort:', aList)

# 5. 课后练习：使用 count() 统计元素出现次数
print('Count of -100:', aList.count(-100))  # 2
print('Count of 10:', aList.count(10))      # 0
```

#### ✅ 复习速记

- 列表用 `[]` 定义，支持任意混合类型和嵌套，且括号内换行无需 `\`。
- `list * n` 是重复列表 `n` 次，不是数学乘法；`append()` 和 `sort()` 均会原地修改列表。
- `x in lst` 检测成员存在性，`lst.count(x)` 统计出现次数。

---

<a id="l234"></a>
### L234. Lists (2 of 2)（列表进阶操作、文档查看与报错解读）

> 🎬 **课程直达**：[Udemy L234](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855876) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：09:29 ｜ 🏷️ **重要程度**：⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **修改前后对比打印法**：
   - 采用 `print(lst) → 修改操作 → print(lst)` 的模式观察变量状态变化。Mike 指出这正是深度学习中「打印模型/张量信息 → 执行操作 → 再次打印验证」的标准调试范式。
2. **列表的插入与删除方法**：
   - `lst.insert(index, value)`：在指定位置 `index` 处插入元素（Python 从 `0` 开始计数，因此 `insert(2, 9)` 会把 `9` 插到人类视角的第 3 个位置）；同样允许插入不同类型（如字符串 `'qwerty'`）。
   - `lst.remove(value)`：删除列表中**第一次出现**的指定值 `value`；若该值不存在，会抛出 `ValueError: list.remove(x): x not in list`。
3. **快速查看方法文档（Docstring）**：
   - 将光标置于函数/方法括号内部，按 **`Shift + Tab`** 即可弹出签名与文档说明（例如查看 `remove` 的参数含义与报错条件）。
4. **混合类型排序报错与 Traceback 定位**：
   - 对同时包含 `int` 和 `str` 的列表调用 `lst.sort()` 会触发 `TypeError: '<' not supported between instances of 'str' and 'int'`，因为字符串与数字之间无法比较大小。
   - **读懂报错信息**：先看报错指向的**行号（Line Number）** 定位出问题的那一行，再读底部的错误类型与文字描述。
5. **降序排序参数 `reverse=True`**：
   - `lst.sort()` 默认升序排列；传入关键字参数 `lst.sort(reverse=True)` 可覆写默认行为，实现**降序排列**。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：Mike 强调在运行实验性代码（如向纯数字列表插入字符串）前，要养成**先做假设（Make a Hypothesis）再运行验证**的习惯——即使预测错误，也能比盲目运行学得更深。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **`remove()` 的单次删除与存在性报错**：`lst.remove(x)` 仅删除首个匹配项，且若重复运行同一单元格（第一次已删掉 `'qwerty'`，第二次再删）会直接抛出 `ValueError`。
> 2. **混合类型无法排序**：保存实验指标时若不小心混入了 `None` 或字符串（如 `'NaN'`），后续调用 `sort()` 或 `max()` 会直接崩溃。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L234 Lists (2 of 2) (无独立 Notebook，按课程讲解完整还原)

lst = [1, 2, 3, 4, 5]
print('Initial:', lst)

# 1. append（末尾追加）与 insert（指定索引插入）
lst.append(7)
lst.insert(2, 9)           # 在索引 2（第 3 位）插入 9
lst.insert(4, 'qwerty')    # 允许插入不同类型
print('After insert:', lst)

# 2. remove（按值删除首次出现的元素）
lst.remove(9)
print('After remove 9:', lst)
# lst.remove(19)           # ValueError: list.remove(x): x not in list
# lst.sort()               # TypeError: '<' not supported between 'str' and 'int'

# 3. 课后练习：先移除字符串，再对剩余数字排序
lst.remove('qwerty')
lst.sort()                 # 默认升序
print('Sorted ascending:', lst)

# 4. 使用 reverse=True 实现降序排序
lst.sort(reverse=True)
print('Sorted descending:', lst)
```

#### ✅ 复习速记

- `insert(idx, val)` 按 0 起始索引插入，`remove(val)` 按值删除首个匹配项（不存在则报 `ValueError`）。
- 光标在括号内按 `Shift + Tab` 查看文档；`sort(reverse=True)` 实现降序排序，但要求列表元素可相互比较。

---

<a id="l235"></a>
### L235. Tuples（元组与可变性概念）

> 🎬 **课程直达**：[Udemy L235](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855878) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：07:40 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **元组（Tuple）的定义方式**：
   - 使用**圆括号 `()`** 定义（如 `atuple = (3, 'asdf', 4.3)`），同样支持混合数据类型与 `* n` 重复运算。
   - **省略括号的隐式定义**：`atuple = 3, 'asdf', 4.3` 同样会创建 `tuple` 对象，但因极易与多重赋值（`a, b = 1, 2`）混淆，Mike 强烈建议**始终显式写出圆括号**。
2. **核心区别：可变（Mutable）vs 不可变（Immutable）**：

| 数据结构 | 定义符号 | 是否有序 | 可变性（Mutability） | 元素修改 `x[0] = ...` | 典型用途 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `list`（列表） | `[]` | 有序 | **可变（Mutable）** | 允许修改、增删 | 动态收集训练 Loss、动态层列表 |
| `tuple`（元组） | `()` | 有序 | **不可变（Immutable）** | 报错 `TypeError` | 固定配置、张量形状 `shape`、函数多返回值 |

   - **Python 常见对象可变性速查**：
     - **可变对象（Mutable）**：`list`、`dict`、`set`（支持原地增删改，内存地址 `id()` 不变）；
     - **不可变对象（Immutable）**：`int`、`float`、`bool`、`str`、`tuple`（创建后值不可原地修改，重新赋值会指向新对象）。
   - **单元素元组写法**：仅含 1 个元素的元组必须加尾逗号 `(3,)`；不加逗号的 `(3)` 只是带括号的整数 `int`。

3. **索引语法统一使用方括号 `[]`**：
   - 无论目标对象是列表还是元组，**读取元素都统一使用方括号**（如 `atuple[0]`），而圆括号 `atuple(0)` 在 Python 中仅表示函数调用，会直接报错。
4. **为什么需要不可变的元组？**：
   - 防止代码运行过程中**意外篡改**不该变动的数据（如图像分辨率 `(224, 224)`、卷积核尺寸 `(3, 3)` 等固定超参数）。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：**列表可变（Mutable），元组不可变（Immutable）**。尝试执行 `atuple[0] = 13` 会抛出 `TypeError: 'tuple' object does not support item assignment`。

> 🎯 **【高频面试】**：面试常问「Python 中 `list` 和 `tuple` 的区别及使用场景」：核心在于可变性；此外，**仅当 `tuple` 内部所有元素也都不可变（可哈希）时**，该 `tuple` 才是可哈希（Hashable）的，可作为字典的键（Key），而 `list` 不能。注意若元组内嵌套了可变对象（如 `t = (1, [2, 3])`），它既不可作为字典的键，其内层列表也仍可被原地修改（`t[1].append(4)` 合法），因为元组不可变锁定的是各槽位的**引用指向**而非嵌套可变对象的内部状态。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：PyTorch 中张量的尺寸 `tensor.shape`（`torch.Size`）本质上就是元组子类，`nn.Conv2d` 的 `kernel_size=(3, 3)`、`stride=(2, 2)` 也广泛使用元组。切勿对元组尝试原地修改，也不要误用圆括号去索引元组。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L235 Tuples (无独立 Notebook，按课程讲解完整还原)

# 1. 创建元组（推荐显式使用圆括号）
atuple = (3, 'asdf', 4.3)
alist  = [3, 'asdf', 4.3]

print(type(atuple))   # <class 'tuple'>
print(atuple * 3)     # 元组同样支持整数倍重复

# 2. 列表的可变性（Mutable）：允许通过索引修改元素
print('Before:', alist)
alist[0] = 13.13      # 可改为不同类型
print('After: ', alist)

# 3. 元组的不可变性（Immutable）：允许读取，禁止修改
print('Tuple index 0:', atuple[0])  # 索引一律用方括号 []，输出 3
# atuple[0] = 13.13   # TypeError: 'tuple' object does not support item assignment
```

#### ✅ 复习速记

- `list` 用 `[]` 可变，`tuple` 用 `()` 不可变；读取两者元素**都用方括号 `[]`**。
- 使用 `tuple` 的核心工程价值是保护固定数据不被意外修改（如张量形状、超参数对）。

---

<a id="l236"></a>
### L236. Booleans（布尔类型、比较运算与逻辑组合）

> 🎬 **课程直达**：[Udemy L236](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855882) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：18:19 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **布尔值（Boolean）的本质与大小写敏感性**：
   - 布尔类型 `bool` 是最基础的逻辑数据类型，仅有两个保留关键字取值：`True` 和 `False`。
   - **严格区分大小写**：首字母必须大写；小写的 `true`/`false` 不是布尔关键字（甚至可被误用作普通变量名）。
2. **比较运算符（Comparison Operators）**：
   - `==`（判等）与 `=`（赋值）截然不同：`test = (4 == 4)` 表示先判断右侧是否相等，再将布尔结果存入 `test`。
   - **跨数值类型判等**：`4 == 4.0` 返回 `True`——尽管 `int` 与 `float` 类型不同，Python 仍认可二者数值相等。
   - 常用比较符号：`>`、`<`、`>=`、`<=`、`!=`（不等于，`!` 表示否定）。
3. **复合逻辑比较（Conjunctive Comparisons）**：
   - `and`（逻辑与）：所有子条件**全部为 `True`** 时结果才为 `True`；
   - `or`（逻辑或）：**至少一个子条件为 `True`** 时结果即为 `True`。
   - 语法要求：即使比较同一变量，也需写出完整条件（如 `x > 5 and x < 15`，不能写成 `x > 5 and < 15`）。
4. **真值转换函数 `bool()` 的底层规则**：

| 输入数据类型 | 转换为 `False` 的情况 | 转换为 `True` 的情况 |
| :--- | :--- | :--- |
| 数值（`int` / `float`） | **仅 `0`（及 `0.0`）** | 任意非零数（包括正数、**负数**如 `-5`） |
| 字符串（`str`） | **仅空字符串 `''` 或 `""`** | 任意非空字符串（包括 `'False'`、**单个空格 `' '`**） |
| 空值与容器（`None` / 容器） | **`None` 与所有空容器**（`[]`、`()`、`{}`、`set()`） | 任意非空容器（即使内部元素为 `[0]` 或 `[False]`） |

5. **课后练习：勾股数检验器（Pythagorean Triplet Checker）**：
   - 接收用户输入的 3 条边 `sidea`、`sideb`、`sidec`，判断 `sidec**2 == sidea**2 + sideb**2`，并将布尔结果 `isPythTriplet` 通过 `str()` 转换后拼接打印。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：记住 `bool()` 的假值（Falsy）规律：数字中仅 `0`/`0.0` 为 `False`，字符串中仅空串 `''` 为 `False`（连空格 `' '` 都是 `True`！），此外 `None` 与空容器（`[]`、`()`、`{}`、`set()`）也为 `False`。这在深度学习中构建布尔掩码（Boolean Mask）和条件开关（Toggle）时极其高频。

> 🎯 **【高频面试】**：**`==`（值比较）vs `is`（身份比较）与小整数缓存池**：`==` 判断两个对象的**值**是否相等（如 `[1, 2] == [1, 2]` 为 `True`），而 `is` 判断两者是否指向**同一内存地址**（等价于 `id(a) == id(b)`，`[1, 2] is [1, 2]` 为 `False`）。由于 CPython 维护了 **`[-5, 256]` 的小整数缓存池**，在此范围内 `a = 100; b = 100; a is b` 往往返回 `True`，但超出该范围或不同代码块中 `is` 可能返回 `False`。因此**比较数值或字符串相等一律用 `==`**，`is` 仅用于与单例对象比较（如 `x is None`、`x is not None`）。

> 💡 **【科研与工程思维】**：测试代码正确性时，**必须同时验证正例（Positive Case，如 `3, 4, 5 → True`）与反例（Counterexample，如 `3, 4.1, 5.5 → False`）**。只测正例无法排除函数写死恒返回 `True` 的低级错误。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **字符串拼接布尔值报错**：`'Result: ' + True` 会抛出 `TypeError: can only concatenate str (not "bool") to str`，必须写成 `str(isPythTriplet)`（或后续学习的 f-string）。
> 2. **张量条件组合**：在纯 Python 中用 `and` / `or`，但到了 NumPy 数组与 PyTorch 张量的逐元素布尔掩码过滤时，必须改用位运算符 `&` / `|` 并加括号（如 `(x > 0) & (x < 1)`）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L236 Booleans (无独立 Notebook，按课程讲解完整还原)

# 1. 布尔关键字与比较运算
t = True
f = False
print(4 == 4.0)    # True（int 与 float 数值相等）
print(7 != 8)      # True
print(7 <= 7)      # True

test = 4 == 45     # 先计算 4 == 45 -> False，再赋值给 test
print(test)        # False

# 2. 逻辑组合：and 与 or
x, y = 10, 20
print(x > 5 and y < 15)  # False
print(x > 5 or  y < 15)  # True

# 3. bool() 类型转换规则
print(bool(0), bool(-10), bool(10))      # False True True
print(bool(''), bool(' '), bool('false')) # False True True

# 4. 课后练习：检验用户输入的三边是否构成勾股数
sidea = float(input('Input length of side a: '))
sideb = float(input('Input length of side b: '))
sidec = float(input('Input length of side c: '))

isPythTriplet = (sidec**2 == sidea**2 + sideb**2)
print('Your answer is ' + str(isPythTriplet) + '!!')
```

#### ✅ 复习速记

- `=` 是赋值，`==` 是判等，`!=` 是不等；`True`/`False` 首字母必须大写。
- `bool(0)` 和 `bool('')` 为 `False`，其余非零数字和非空字符串（含空格）均为 `True`。
- 测试逻辑代码务必同时验证正例与反例。

---

<a id="l237"></a>
### L237. Dictionaries（字典：键值对映射与常用方法）

> 🎬 **课程直达**：[Udemy L237](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855884) ｜ 📂 **所属章节**：Section 27: Python intro: Data types ｜ ⏱️ **时长**：11:51 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **字典（Dictionary）的核心结构：键值对（Key-Value Pairs）**：
   - 使用**花括号 `{}`** 定义，每项由 `key: value` 组成，项之间用逗号分隔；键与值严格成对出现，不可缺一。
   - **Python 常用容器括号总览**：
     - `[]` 方括号 → `list`（列表，有序可变）
     - `()` 圆括号 → `tuple`（元组，有序不可变）
     - `{k: v}` / `{}` 花括号 → `dict`（字典，键值对映射、可变；注意空 `{}` 是空字典而非空集合）
     - `{a, b}` / `set()` → `set`（集合，无序、可变且元素自动去重，创建空集合必须用 `set()`）
2. **创建、读取与修改字典**：
   - **方式一（空初始化后逐项填充）**：`D = dict()`（或 `D = {}`），随后通过方括号按键赋值 `D['name'] = 'Mike'`、`D['ageRange'] = [20, 50]`。
   - **方式二（字面量直接创建）**：`E = {'name': 'Mike', 'ageRange': [20, 50], 'FavColor': 'purple'}`。
   - **按 Key 检索与可变性（Mutable）**：字典按**键名**而非位置序号访问（如 `D['name']`），且支持随时覆写键值（`D['name'] = 'Mike Cohen'`），属于可变对象。
3. **字典检视方法与成员检测**：
   - `E.keys()`：返回所有键的视图对象（`dict_keys`）；
   - `E.values()`：返回所有值的视图对象（`dict_values`）；
   - `E.items()`：返回由 `(key, value)` 元组组成的全部键值对（`dict_items`）。
   - **`in` 运算符默认只查键（Keys）**：`'name' in E` 返回 `True`，而 `'Mike' in E` 返回 `False`（即使 `'Mike'` 是值）。
4. **Tab 自动补全（Tab Completion）**：
   - 输入 `E.` 后按 **`Tab`** 键，Colab/Jupyter 会列出该对象所有可用的方法（如 `keys`、`values`、`items`），无需死记硬背。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：字典是深度学习与 PyTorch 中**出镜率最高**的复合容器：PyTorch 模型权重保存 `model.state_dict()`、优化器状态、超参数配置 `config` 以及多指标实验结果汇总，全部基于 `dict` 构建。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **`in` 只检查 Key，不检查 Value**：若要判断某个值是否在字典中，需显式写 `val in E.values()`。
> 2. **访问不存在的 Key 会报 `KeyError`**：在读取可选超参数时，工程上常配合 `E.get('lr', 1e-3)` 提供默认值。
> 3. **关于字典顺序的现代补充**：Mike 提到字典不应依赖位置序号索引（应按键名索引）；在 Python 3.7+ 中，字典底层已保证保留**插入顺序**，但逻辑上仍应始终通过 Key 访问。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L237 Dictionaries (无独立 Notebook，按课程讲解完整还原)

# 1. 初始化空字典并添加键值对
D = dict()
D['name']     = 'Mike'
D['ageRange'] = [20, 50]
print(D)

# 2. 直接用花括号创建字典
E = {
    'name':     'Mike',
    'ageRange': [20, 50],
    'FavColor': 'purple'
}

# 3. 检索、修改与成员检测
print(D['name'])          # Mike
D['name'] = 'Mike Cohen'  # 字典是可变的（Mutable）

print('name' in E)        # True（检查的是 Key）
print('Mike' in E)        # False（不会检查 Value）

# 4. 检视键、值与键值对
print(E.keys())
print(E.values())
print(E.items())          # 返回 (key, value) 元组集合

# 5. 课后练习：输入两个数，存入字典并保存乘积
D = dict()
num1 = float(input('Give me a number, please: '))
num2 = float(input('Give me another number, pretty please: '))

D['firstNum']  = num1
D['secondNum'] = num2
D['product']   = num1 * num2

print(D.items())
```

#### ✅ 复习速记

- 字典用 `{key: value}` 定义，通过 `D[key]` 读写，支持动态修改；`in` 仅判断键是否存在。
- 掌握三大视图方法：`keys()`、`values()`、`items()`，善用 `obj.` + `Tab` 自动补全探索对象方法。

---

<a id="l238"></a>
### L238. Indexing（索引：0 起始计数、负索引与嵌套访问）

> 🎬 **课程直达**：[Udemy L238](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855888) ｜ 📂 **所属章节**：Section 28: Python intro: Indexing, slicing ｜ ⏱️ **时长**：12:30 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **0 起始索引（Zero-Based Indexing）**：
   - 与 MATLAB、Julia 等从 1 开始计数的科学计算语言不同，Python 从 **`0`** 开始编号：第 1 个元素索引为 `0`，第 4 个元素索引为 `3`。
   - **索引语法统一**：无论是 `list` 还是 `tuple`，索引一律使用方括号 `seq[idx]`。
2. **索引类型必须为整数 `int`**：
   - 索引值只能是整数（或切片），即便是 `4.0` 这样的浮点整数也会报错 `TypeError: list indices must be integers or slices, not float`。若计算得到的索引为浮点数，必须先用 `int(idx)` 强制转换。
3. **负索引（Negative Indexing）与末尾元素访问**：
   - 若尝试用 `alist[len(alist)]` 访问最后一个元素，会触发 `IndexError: list index out of range`（因为长度为 6 时合法正向索引为 `0..5`）。
   - **优雅写法**：使用负索引从尾部反向回绕——`alist[-1]` 取**最后一个元素**，`alist[-2]` 取倒数第二个元素。

```text
列表 alist = [  4,    6,    2,   -6,  'qwerty',  10.01 ]
正向索引:       0     1     2     3       4         5
负向索引:      -6    -5    -4    -3      -2        -1
```

4. **纯 Python 列表不支持列表/元组多索引**：
   - 像 MATLAB 中那样写 `alist[[3, 5]]` 或 `alist[(3, 5)]` 在纯 Python `list` 上均会报 `TypeError`（此类花式索引需借助 NumPy 数组或列表推导式实现）。
5. **嵌套结构链式索引（Chained Indexing）**：
   - 当列表中嵌套了子列表或字典时，可先提取中间变量（`tmp = alist[4]; tmp[1]`），更 Pythonic 的写法是直接链式索引：`alist[4][1]` 或 `listlist[4]['Penguin']`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：`trainAcc[-1]` 是深度学习中最常用的写法之一——无论训练了 100 轮还是 5000 轮，无需提前知道数组长度，直接用 `[-1]` 即可取出模型训练结束时的**最终准确率或最终 Loss**。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **Off-by-one 越界错误**：牢记长度为 `N` 的序列，最大正向索引是 `N - 1`，而不是 `N`。
> 2. **浮点索引报错**：在做数据集划分（如 `split_idx = 0.8 * len(data)`）时，乘法会产生 `float`，直接用于索引或切片会报错，务必包裹 `int(0.8 * len(data))`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L238 Indexing (无独立 Notebook，按课程讲解完整还原)

# 1. 0 起始索引与负索引
alist = [4, 6, 2, -6, 'qwerty', 10.01]
print(alist[0])     # 4（第 1 个元素）
print(alist[3])     # -6（第 4 个元素）
print(alist[-1])    # 10.01（最后一个元素）
print(alist[-2])    # 'qwerty'（倒数第二个元素）

# 2. 浮点索引需先转为 int
idx = 4.0
print(alist[int(idx)])  # 'qwerty'

# 3. 嵌套列表的链式索引
nested = [4, 6, 2, -6, [10, 20, 30], 10.01]
print(nested[4][1])     # 先取索引 4 的子列表 [10, 20, 30]，再取其索引 1 -> 20

# 4. 课后练习：从包含列表与字典的嵌套结构中提取 'Penguin' 的属性
listlist = [
    4, 'hi', [5, 4, 3], 'yo',
    {'Squirrel': 'cute', 'Penguin': 'yummy'}
]
print(listlist[4]['Penguin'])  # yummy
```

#### ✅ 复习速记

- Python 索引从 `0` 开始，索引值必须为 `int`；`[-1]` 直接访问末尾元素，最常用于读取最终 Epoch 指标。
- 嵌套容器采用链式索引从左到右逐层剥离（如 `listlist[4]['Penguin']`）。

---

<a id="l239"></a>
### L239. Slicing（切片语法、降采样与序列反转）

> 🎬 **课程直达**：[Udemy L239](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855890) ｜ 📂 **所属章节**：Section 28: Python intro: Indexing, slicing ｜ ⏱️ **时长**：11:45 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **`range()` 函数与「左闭右开」铁律**：
   - `range(5, 11)` 生成一个 `range` 类型对象，包含从 `5` 到 `10` 的整数——**上界 `11` 是不包含的（Exclusive Upper Bound）**。
   - 使用 `list(range(5, 11))` 可将其显式转换为列表 `[5, 6, 7, 8, 9, 10]`。
2. **切片完整语法 `seq[start : stop : skip]`**：
   - `start`：起始索引（**包含**，省略时默认为 `0`）；
   - `stop`：终止索引（**不包含**，省略时默认到末尾）；
   - `skip`（步长/step）：每次跳跃的索引数（省略时默认为 `1`）。
   - **常用简写速查**：
     - `a[:3]`：取索引 `0, 1, 2`（前 3 个元素）；
     - `a[3:]`：从索引 `3` 一直取到末尾；
     - `a[::2]`：从 `0` 开始每隔 2 个取 1 个（偶数索引：`5, 7, 9`）；
     - `a[1::2]`：从 `1` 开始每隔 2 个取 1 个（奇数索引：`6, 8, 10`）；
     - `a[::-1]`：步长为 `-1`，从后向前完整**反转序列**。
3. **切片在深度学习中的应用：数据降采样（Downsampling）**：
   - 当模型训练了数千个 Epoch 时，直接绘制全部数据点会导致曲线过于密集杂乱；利用 `losses[::10]` 步长切片可一键实现等间隔降采样可视化。
4. **字符串切片与课后练习**：
   - 切片不仅适用于 `list`/`tuple`/NumPy 数组，同样适用于 **`str`（字符串）**。
   - **课后练习**：从一段包含倒序隐藏句子的字符串 `text` 中，通过负步长切片 `text[-8:4:-1]` 反向提取出 `'Mike is a nice guy'`。
   - **预告**：若想对纯 Python 列表一次性提取多个**不连续/非等距**的任意索引（如第 1、3、8 位），需使用后续章节的**列表推导式（List Comprehension）**，或转换为 NumPy 数组。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：Python 中 `range(start, stop)` 与切片 `seq[start:stop:step]` 全部严格遵循 **左闭右开 `[start, stop)`** 原则：包含 `start`，**不包含 `stop`**。长度正好等于 `stop - start`（步长为 1 时）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **负步长时的边界方向与省略规则**：当 `step < 0`（如 `text[-8:4:-1]`）时，切片是从右向左扫描，因此 `start` 必须在 `stop` 的**右侧**，否则返回空序列 `[]` 或 `''`。此外，负步长时省略 `start` 默认从最末尾开始，省略 `stop` 默认一直取到索引 `0`（含 `0`）；若想从索引 `3` 反向取到开头必须省略 `stop` 写成 `a[3::-1]`，**切勿**写成 `a[3:-1:-1]`（因为 `-1` 指末尾元素而非「开头左侧」，会导致返回空序列 `[]`）。
> 2. **PyTorch 负步长限制**：Python 列表和 NumPy 数组支持 `a[::-1]`，但 PyTorch 张量目前不支持负步长切片（会报错 `ValueError: step must be greater than zero`），反转张量需用 `torch.flip(tensor, dims=[0])`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L239 Slicing (无独立 Notebook，按课程讲解完整还原)

# 1. range 与左闭右开特性
a = list(range(5, 11))
print(a)          # [5, 6, 7, 8, 9, 10]（不含 11）

# 2. 基础切片：start:stop:skip
print(a[:3])      # [5, 6, 7]（索引 0, 1, 2）
print(a[1:3])     # [6, 7]
print(a[3:])      # [8, 9, 10]（索引 3 到末尾）

# 3. 步长切片（降采样）与序列反转
print(a[::2])     # [5, 7, 9]（隔一个取一个）
print(a[1::2])    # [6, 8, 10]
print(a[::-1])    # [10, 9, 8, 7, 6, 5]（反转列表）

# 显式使用变量控制切片参数
start, stop, skip = 0, 3, 1
print(a[start:stop:skip])  # [5, 6, 7]

# 4. 课后练习：使用负步长切片从字符串中提取倒序隐藏文本
text = '345dfyug ecin a si ekiM 93845d'
# 目标：提取 'Mike is a nice guy'（起点指向 'M'，终点位于 'y' 左侧一位，步长 -1）
print(text[-8:4:-1])           # Mike is a nice guy（与正文切片写法一致）
idx_M = text.index('M')        # 22
idx_y = text.index('y')        # 5
print(text[idx_M:idx_y-1:-1])  # Mike is a nice guy（等价于 text[22:4:-1]）
```

#### ✅ 复习速记

- 切片完整格式为 `[start:stop:step]`，遵循**含头不含尾**原则；`[::k]` 用于等距降采样，`[::-1]` 用于序列反转。
- 切片适用于列表、元组、字符串与 NumPy 数组；PyTorch 张量反转需改用 `torch.flip()`。

---

<a id="l240"></a>
### L240. Inputs and outputs（函数的输入、输出与调用规范）

> 🎬 **课程直达**：[Udemy L240](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855900) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：07:01 ｜ 🏷️ **重要程度**：⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **内置函数 `sum()` 与输入类型约束**：
   - `sum([10, 20, 30])` 对数值列表求和；支持 `int` 与 `float` 混合求和。
   - 若列表中混入字符串 `str` 或嵌套子列表 `list`，`sum()` 会抛出 `TypeError`（不支持 `int` 与 `str`/`list` 相加）。
2. **函数调用必须使用圆括号 `()`**：
   - 切勿混淆函数调用与索引：写 `sum[10, 20]` 会触发 `TypeError: 'builtin_function_or_method' object is not subscriptable`，因为 Python 误以为你要对函数对象 `sum` 做索引。
3. **函数数据流规范（Inputs & Outputs）**：
   - **输入（Inputs）**：写在函数名右侧的圆括号内，多个输入用逗号分隔，如 `func(in1, in2)`；
   - **输出（Outputs）**：通过等号 `=` 接收到左侧变量中，多个输出同样用逗号分隔，如 `out1, out2 = func(in1, in2)`。
4. **课后练习：用基础内置函数计算算术均值**：
   - Python 基础内置环境中没有 `mean()` 函数，但可组合 `sum(var) / len(var)` 手动计算均值。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：Mike 在演示中特意将测试列表改为 `[10, 20, 30]`，因为人类一眼就能心算出均值是 `20`，便于立刻核验公式。测试任何统计/深度学习函数时，优先用**极简可心算样本**做验证。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：**变量重命名残留 Bug**——Mike 在视频中现场踩了一个极其经典的坑：把 `output` 改名为 `output1`，但下面的 `print(output)` 忘记同步修改，导致程序继续打印内存中残留的旧 `output` 值而不报错！在 Colab 中重命名变量后，务必检查所有引用处，必要时重启 Runtime 彻底清除旧变量。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L240 Inputs and outputs (无独立 Notebook，按课程讲解完整还原)

# 1. sum() 支持 int 与 float 混合，不支持 str 或嵌套 list
var = [10, 20, 30.5]
output = sum(var)
print('The sum is ' + str(output))

# 2. 函数调用必须用 ()，不能用 []
# sum[10, 20]  # TypeError: 'builtin_function_or_method' object is not subscriptable

# 3. 课后练习：不依赖外部库计算算术平均数
var = [10, 20, 30]
mean_val = sum(var) / len(var)
print('The mean is ' + str(mean_val))  # 20.0
```

#### ✅ 复习速记

- 函数调用永远用圆括号 `()`，多输入/多输出均用逗号 `,` 分隔；`output = func(in1, in2)`。
- 在 Notebook 中修改变量名时，务必同步更新下游所有引用，防止读到内存里的旧变量。

---

<a id="l241"></a>
### L241. Python libraries (numpy)（科学计算基石 NumPy 与原地/非原地操作）

> 🎬 **课程直达**：[Udemy L241](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855906) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：14:20 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战 / Python基础）

#### 📌 核心内容详解

1. **为什么需要外部库（Libraries）？**：
   - Python 核心安装保持极简轻量以保证启动速度，将数值计算、数据处理、深度学习等专业能力拆分到独立库（如 `numpy`、`pandas`、`torch`）中按需导入。
   - **标准导入方式**：`import numpy as np`（全行业通用别名 `np`）；后续通过 `np.mean()` 等前缀调用。
   - **按需导入单个函数**：`from numpy import mean`（或 `from numpy import mean as m`，但单字母别名可读性差，不推荐）。
   - **会话生命周期**：同一运行时内只需 `import` 一次；若点击 `Runtime → Restart runtime` 清空工作区，所有导入和变量都会丢失，需重新执行导入单元格。
2. **核心数据结构：`numpy.ndarray`（N 维数组）**：
   - `np.linspace(1, 7, 5)`：在 `[1, 7]` 闭区间内生成 5 个等间隔浮点数 `[1., 2.5, 4., 5.5, 7.]`，返回类型为 `numpy.ndarray`（支持向量、矩阵乃至高维张量）。
   - `np.array(numbers)`：将普通 Python `list` 转换为 `numpy.ndarray`。
   - **方法 vs 函数调用**：既可调用数组对象的方法（`numbers_np.mean()`、`numbers_np.min()`、`numbers_np.max()`），也可调用模块函数（`np.max(numbers_np)`）；且 NumPy 模块函数大多直接兼容纯 Python 数值列表（如 `np.mean([1, 2, 3])`）。
3. **关键概念：原地操作（In-place）vs 非原地操作（Out-of-place）**：

| 操作写法 | 类型 | 是否直接修改原变量 `nn` | 返回值 |
| :--- | :--- | :--- | :--- |
| `nn.sort()` | 数组方法（**In-place**） | **是**（原数组被就地改写） | `None` |
| `nns = np.sort(nn)` | 模块函数（**Out-of-place**） | **否**（原数组保持原序不变） | 排序后的新数组 |

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：Mike 指出本课程深度学习部分 **99% 以上的视频都会用到 NumPy**。务必清晰区分 **In-place（原地修改）** 与 **Out-of-place（返回新副本）**，避免在不知情的情况下破坏原始数据。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **PyTorch 中的原地操作命名约定**：PyTorch 明确用**末尾下划线 `_`** 标记原地操作（如 `x.add_(1)`、`nn.ReLU(inplace=True)`）。在自动求导（Autograd）计算图中，随意对需要求梯度的叶子张量执行原地修改会触发 `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`！
> 2. **`np.linspace` 是闭区间**：与 `range(a, b)` 的左闭右开不同，`np.linspace(1, 7, 5)` **默认包含右端点 `7`**！

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L241 Python libraries (numpy) (无独立 Notebook，按课程讲解完整还原)

import numpy as np

# 1. 列表转 NumPy 数组与基础统计
numbers    = [1, 2, 3, 4, 5]
numbers_np = np.array(numbers)
print(type(numbers))     # <class 'list'>
print(type(numbers_np))  # <class 'numpy.ndarray'>

# NumPy 函数兼容 list，ndarray 也自带同名方法
print(np.mean(numbers), numbers_np.mean())  # 3.0 3.0
print(numbers_np.min(), numbers_np.max())   # 1 5

# 2. 生成等间隔数组（注意：默认包含端点 7）
x = np.linspace(1, 7, 5)
print(x)  # [1.  2.5 4.  5.5 7. ]

# 3. In-place（原地）vs Out-of-place（非原地）排序对比
n  = [4, 3, 5, 1, 2]
nn = np.array(n)

# Out-of-place：np.sort() 不改变原数组 nn，返回新数组
nns = np.sort(nn)
print('Original nn after np.sort:', nn)   # [4 3 5 1 2]（未变）
print('New sorted nns:           ', nns)  # [1 2 3 4 5]

# In-place：nn.sort() 直接修改原数组 nn
nn.sort()
print('Original nn after nn.sort():', nn) # [1 2 3 4 5]（已变）
```

#### ✅ 复习速记

- 标准导入为 `import numpy as np`；重启 Runtime 后必须重新运行 `import`。
- `np.linspace(a, b, num)` 生成含端点的等距 `ndarray`；`nn.sort()` 原地修改原数组，`np.sort(nn)` 返回新数组不改动原数据。

---

<a id="l242"></a>
### L242. Python libraries (pandas)（表格数据处理库 Pandas 与警告/错误辨析）

> 🎬 **课程直达**：[Udemy L242](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855910) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：13:57 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（Python基础）

#### 📌 核心内容详解

1. **Pandas 定位与适用场景**：
   - 标准导入：`import pandas as pd`。
   - 专为二维**表格型数据（Observations × Features，行 = 样本观测，列 = 特征）** 设计，类似可编程的 Excel 电子表格。
   - 在传统机器学习与表格类深度学习数据集中广泛使用；但在高维张量（如 4D 图像 `[B, C, H, W]`）场景中仍以 NumPy/PyTorch 为主。
2. **用 NumPy 生成高斯随机数据并组装 `DataFrame`**：
   - `np.random.randn(N)` 从标准正态分布 `N(0, 1)`（均值 0、标准差 1）中采样 `N` 个随机数；`np.random.randn(5, 5)` 生成 5×5 随机矩阵。
   - 模拟数据集流程：
     1. `var1 = np.random.randn(100) * 5 + 20`（模拟均值约 20℃、标准差 5℃ 的气温）；
     2. `var2 = np.random.randn(100) > 0`（模拟是否吃冰淇淋的布尔值）；
     3. 用字典将列名与数据数组打包：`D = {labels[0]: var1, labels[1]: var2}`；
     4. 传入构造函数生成表格：`df = pd.DataFrame(data=D)`。
3. **大小写敏感与常用统计方法**：
   - Python 严格区分大小写：`pd.DataFrame`（`D` 和 `F` 均大写）若误写为 `pd.Dataframe` 会直接抛出 `AttributeError`。
   - `df.head()` 查看前 5 行；`df.count()` 统计各列非空样本数；`df.mean()` 计算各列均值（Pandas 会自动把布尔列的 `False`/`True` 视为 `0`/`1`，因此均值约 0.50 代表 50% 为 `True`）。
4. **Warning（警告）vs Error（错误）的本质区别**：
   - 在课后练习计算 `0` 到 `10` 的自然对数 `np.log(nums)` 时，由于 `log(0)` 在数学上无定义，计算机将其表示为负无穷 `-inf`，并打印 `RuntimeWarning: divide by zero encountered in log`。
   - **Error（错误）**：代码存在语法或运行故障，**程序立即终止**；
   - **Warning（警告）**：Python 提示「此处可能存在非预期数值行为」，但**代码会继续执行**，开发者需主动检视并确认是否合理。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：熟练掌握 **Dict → `pd.DataFrame`** 的表格构建流程，以及 `df.head()`、`df.count()`、`df.mean()` 快速探索数据集（EDA）的起手式。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **`log(0) = -inf` 是深度学习 Loss 爆炸/出现 `NaN` 的头号元凶**：在交叉熵损失 `-y log(p)` 中，若预测概率 `p = 0` 会直接产生 `-inf` 并污染梯度。工程上必须使用数值稳定的内置损失（如 `nn.CrossEntropyLoss`、`nn.BCEWithLogitsLoss`）或加极小平滑项 `eps = 1e-8`（`log(p + 1e-8)`）。
> 2. **遇到 `AttributeError` 先查大小写与拼写**：如 `DataFrame`、`DataLoader`、`CrossEntropyLoss` 等均采用驼峰命名。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L242 Python libraries (pandas) (无独立 Notebook，按课程讲解完整还原)

import numpy as np
import pandas as pd

# 1. 生成模拟数据并构建 DataFrame
var1   = np.random.randn(100) * 5 + 20   # 均值≈20, 标准差≈5 的正态分布
var2   = np.random.randn(100) > 0        # 布尔数组（约 50% True）
labels = ['Temp (C)', 'IceCream']

D  = {labels[0]: var1, labels[1]: var2}
df = pd.DataFrame(data=D)

print(df.head())     # 查看前 5 行
print(df.count())    # 统计每列样本数
print(df.mean())     # 布尔列自动按 False=0, True=1 计算均值

# 2. 课后练习：构建包含 0~10 的原值、平方与自然对数的 DataFrame
nums = np.array(range(11))  # 0, 1, ..., 10（共 11 行）
df_math = pd.DataFrame({
    'nums':   nums,
    'square': nums**2,
    'log':    np.log(nums)  # 注意：nums[0]=0 会触发 RuntimeWarning 并产生 -inf
})
print(df_math)
```

#### ✅ 复习速记

- `import pandas as pd`，`pd.DataFrame(dict)` 创建二维表格（行 = 样本，列 = 特征）；`df.mean()` 会自动将布尔列转为 0/1 求比例。
- **Error 中断程序，Warning 不中断程序但必须排查**（如 `np.log(0)` 产生 `-inf`）。

---

<a id="l243"></a>
### L243. Getting help on functions（函数文档查询与源码检视技巧）

> 🎬 **课程直达**：[Udemy L243](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855914) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：07:36 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐（科研与工程必备 / Python基础）

#### 📌 核心内容详解

1. **为什么必须掌握查文档能力？**：
   - Python 及其科学计算生态（NumPy、Pandas、PyTorch）包含海量函数，无人能靠死记硬背记住全部参数顺序与默认值；能否快速查阅 **Docstring（文档字符串）** 直接决定开发效率。
2. **四种官方查文档与看源码的方式**：

| 查询方式 | 适用环境 | 显示内容与特点 |
| :--- | :--- | :--- |
| 括号内按 **`Shift + Tab`** | Colab / Jupyter | 弹出轻量悬浮窗，显示函数签名、参数说明与示例（Mike 最常用，不占屏幕空间） |
| **`func?`**（单问号） | Colab / Jupyter / IPython | 在右侧边栏打开完整 Docstring（含参数、返回值、示例及 `See Also` 相关函数） |
| **`func??`**（双问号） | Colab / Jupyter / IPython | 除 Docstring 外，直接展示该函数的 **Python 原始实现源码**（对纯 Python 函数如 `np.linspace??` 有效；C 编译内置函数如 `sum??` 无源码） |
| **`help(func)`** | 任意 Python 环境 | 直接在当前单元格输出区域打印完整文档 |

3. **实战演练：通过文档发现隐藏可选参数**：
   - 查看 `sum` 文档得知其签名为 `sum(iterable, start=0)`，从而发现可传入第二个可选参数 `start`（如 `sum([1, 2, 3], 10)` 返回 `16`）。
   - 查看 `np.linspace?` 的 `See Also` 栏目，可顺藤摸瓜发现功能相近的 `np.arange`、`np.logspace` 等函数。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 💡 **【科研与工程思维】**：善用 **`??` 直接阅读库源码**是进阶深度学习工程师的杀手锏。在 PyTorch 中，执行 `nn.Linear??` 或 `nn.CrossEntropyLoss??` 可以直接看到官方层的权重初始化方式与前向传播源码，彻底消除「黑盒感」。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：遇到新函数时，先用最简小数据（如 `x = [1, 2, 3]`）搭配文档中的 **Examples** 亲自运行验证，确认输入维度顺序（例如 `dim=0` 还是 `dim=1`）后再接入正式训练管线。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L243 Getting help on functions (无独立 Notebook，按课程讲解完整还原)

import numpy as np

# 1. 通过查看 sum 的文档发现可选参数 start（默认为 0）
x = [1, 2, 3]
print(sum(x))       # 6
print(sum(x, 10))   # 16（从 10 开始累加）
print(sum(x, -6))   # 0

# 2. 四种查看文档与源码的方式（在 Jupyter / Colab 中运行）
# 方式一：光标放在 sum() 括号内按 Shift + Tab
# 方式二：单问号查看侧边栏文档
# sum?
# np.linspace?

# 方式三：双问号查看 Python 源码（适用于非 C 编译函数）
# np.linspace??

# 方式四：通用内置 help() 函数
help(sum)
```

#### ✅ 复习速记

- 查文档四件套：`Shift + Tab`（轻量弹窗）、`func?`（完整文档）、`func??`（直看源码）、`help(func)`（通用打印）。
- 重点关注文档中的**参数默认值**、**Examples 示例**与 **See Also 相关函数**。

---

<a id="l244"></a>
### L244. Creating functions（自定义函数、Lambda 表达式与数值溢出初探）

> 🎬 **课程直达**：[Udemy L244](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855918) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：20:27 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / Python基础）

#### 📌 核心内容详解

1. **自定义函数的三段式结构与缩进规则**：
   - **函数头**：`def funcName(in1, in2):`（关键字 `def` + 函数名 + 括号参数列表 + 末尾冒号 `:`）。
   - **函数体**：必须**缩进（Indentation）**；一旦取消缩进回到行首左对齐，即表示函数体结束。
   - **返回值**：`return out1, out2`。多返回值本质上会被自动打包为一个 **`tuple`**，调用方既可用单变量接收整个元组（`res = func(...)`），也可直接解包（`out1, out2 = func(...)`）。
2. **调用函数 vs 引用函数对象**：
   - 只写 `awesomeFunction` 而不加括号，Python 仅返回 `<function __main__.awesomeFunction>` 不会执行代码；**必须加圆括号 `awesomeFunction()`** 才会真正调用。
   - **补充 Colab 快捷键**：`Shift + Enter` = 运行当前单元格并自动跳转到下一单元格。
3. **匿名/单行函数 `lambda`**：
   - 语法：`funname = lambda x: x**2 - 1`（关键字 `lambda` + 输入参数 + 冒号 `:` + 单行计算表达式）。
   - 仅适合极简短的一次性运算，复杂多步逻辑应始终使用标准 `def` 定义。
4. **课后练习与重要发现：阶乘函数与整数溢出（Numerical Overflow）**：
   - 使用 `np.prod(np.arange(1, n+1))` 实现自定义阶乘函数 `myfactorial(n)`，并与标准库 `math.factorial(n)` 逐一对比验证。
   - **惊人实验发现**：在 64 位整数（`int64`）下，当 `n ≤ 20` 时两者完全一致（`20! ≈ 2.43 × 10¹⁸`）；但从 `n = 21` 起即发生溢出，当 `n = 22` 时，**`myfactorial(22)` 竟然变成了负数！**
   - **原理解析**：`int64` 有符号整数上限约 `9.22 × 10¹⁸`，`21! ≈ 5.11 × 10¹⁹` 与 `22! ≈ 1.12 × 10²¹` 超出上限发生**整数溢出（Overflow）** 回绕为负数；而 Python 原生 `math.factorial` 支持任意精度大整数，不会溢出。Mike 强调：深度网络多层连乘中同样极易出现数值溢出（导致 `inf`/`NaN`）！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：缩进（Indentation）在 Python 中不是为了美观，而是**决定代码归属范围的强制语法**；函数多返回值会自动打包为 `tuple`，支持解包赋值（如深度学习中常见的 `trainAcc, testAcc, losses = trainTheModel()`）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **漏写括号不执行**：定义好训练函数或激活函数后，若写成 `model.eval` 而漏写括号 `model.eval()`，Python 不会报错，但模型根本没切换评估模式！
> 2. **数值溢出（Overflow）意识**：NumPy/PyTorch 采用定宽数值类型（`int64` / `float32` / `float16`），在指数运算 `exp(x)` 或深层网络连乘中极易溢出，需配合 Log-Sum-Exp 技巧、梯度裁剪（Gradient Clipping）或归一化层稳定数值。
> 3. **可变默认参数陷阱 `def f(x=[]):`**：Python 函数默认参数在**函数定义（`def`）时只求值一次**，而非每次调用重建。若写成 `def add_item(v, buf=[]): buf.append(v); return buf`，多次调用会共享并不断累积同一个列表！正确写法是使用 `None` 哨兵：`def add_item(v, buf=None): if buf is None: buf = []`。
> 4. **Lambda 闭包晚绑定（Late Binding）陷阱**：在循环中批量生成 lambda（如 `funcs = [lambda x: x + i for i in range(3)]`）时，lambda 捕获的是循环变量 `i` 的引用而非当前值，循环结束后调用所有函数都会按最终值 `i = 2` 计算！修复方法是利用默认参数实现早绑定：`[lambda x, i=i: x + i for i in range(3)]`。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L244 Creating functions (无独立 Notebook，按课程讲解完整还原)

import numpy as np
import math

# 1. 无参函数与缩进边界
def awesomeFunction():
    print(1 + 1)

awesomeFunction()  # 必须加 () 才会执行，输出 2

# 2. 带多输入、多返回值的函数（返回值为 tuple）
def superAwesomeFunction(input1, input2):
    prod = input1 * input2
    summ = input1 + input2
    return prod, summ

res = superAwesomeFunction(10, -7)      # 接收为 tuple: (-70, 3)
out1, out2 = superAwesomeFunction(10, -7)  # 直接解包为两个变量
print('Tuple:', res, '| Unpacked:', out1, out2)

# 3. Lambda 简写函数
funname = lambda x: x**2 - 1
print('lambda(4) =', funname(4))  # 15

# 4. 课后练习：自定义阶乘函数 vs math.factorial（演示数值溢出）
def myfactorial(n):
    return np.prod(np.arange(1, n + 1, dtype=np.int64))

for y in [5, 16, 22]:
    print(f'n={y:2d} | myfactorial: {myfactorial(y)} | math.factorial: {math.factorial(y)}')
# 注意：int64 从 y=21 起即发生整数溢出，y=22 会输出负数 -1250660718674968576！
```

#### ✅ 复习速记

- 函数结构：`def name(args):` + 缩进体 + `return vals`；调用函数必须带 `()`。
- 简短单行运算可用 `lambda x: expr`；多返回值本质是 `tuple`，可直接解包。
- NumPy/PyTorch 定宽数值在大数连乘时可能发生**数值溢出（Overflow）**，深度学习训练中需时刻警惕。

---

<a id="l245"></a>
### L245. Global and local variable scopes（全局与局部作用域及抽样变异性）

> 🎬 **课程直达**：[Udemy L245](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855924) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：13:20 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试 / Python基础）

#### 📌 核心内容详解

1. **两条作用域黄金法则（Scope Rules）**：

```text
┌───────────────────────────────────────────────────────────┐
│ Global Scope（全局作用域：函数外部的整个工作区）           │
│   x = 3, z = 13                                           │
│   ┌───────────────────────────────────────────────────┐   │
│   │ Local Scope（局部作用域：函数 funfun() 内部）      │   │
│   │   x = 7, y = 10  <-- 仅函数内可见，执行完毕即销毁  │   │
│   │   可读外部全局变量 z (13)，但同名局部 x 不改外部 x │   │
│   └───────────────────────────────────────────────────┘   │
│   外部访问 y -> NameError；外部 x 仍保持 3                 │
└───────────────────────────────────────────────────────────┘
```

   - **规则 1（局部作用域 Local Scope）**：在函数内部创建的变量仅在函数执行期间存活，函数一旦结束即被销毁，外部无法访问。
   - **规则 2（全局作用域 Global Scope）**：在函数外部创建的变量在整个工作区均可见，函数内部也可以直接读取（即使未作为参数传入）。
2. **`None` 空类型与变量遮蔽（Shadowing）**：
   - 若函数未写 `return` 语句，默认返回 Python 特殊空值 **`None`**；因此 `print(funfun())` 会先执行函数内的打印，再打印出函数返回值 `None`。
   - 若函数内外存在同名变量（全局 `x = 3`，局部 `x = 7`），Python 会将二者视为完全独立的变量，局部赋值不会改动全局 `x`。Mike 强烈建议**避免在函数内复用全局变量名**，以防阅读和调试混淆。
   - **完整 LEGB 查找链与 `global` / `nonlocal`**：Python 查找变量严格按 **L（Local 局部）→ E（Enclosing 嵌套外层函数）→ G（Global 模块全局）→ B（Built-in 内置，如 `len`/`sum`）** 顺序进行。若函数内试图对同名变量执行重新绑定（如 `x += 1`），Python 会在编译期把 `x` 视为局部变量，导致直接触发 **`UnboundLocalError`**；若确需修改外部变量，修改全局变量须显式声明 `global x`，修改嵌套外层函数变量须显式声明 `nonlocal x`。切勿用内置名（如 `list = ...`、`sum = ...`）命名变量，以免遮蔽 Built-in 作用域。
3. **课后练习：抛硬币模拟实验与「抽样变异性（Sampling Variability）」**：
   - 编写 `coinflip(N)`，利用 `np.mean(np.random.randn(N) > 0)` 模拟抛 `N` 次均匀硬币并打印正面朝上的百分比。
   - **统计学直觉**：当 `N` 很小时（如 `N = 4` 或 `20`），每次运行的正面比例波动极大（如 25%、60%）；随着 `N` 不断增大，样本均值会越来越稳定地收敛于理论期望 50%。这就是统计学与深度学习中至关重要的**抽样变异性（Sampling Variability）** 与大数定律！

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：函数内部变量是**局部的**（用完即毁），函数外部变量是**全局的**（函数内可读）。任何希望从函数内部「带出来」的计算结果，都必须通过 `return` 显式返回！

> 💡 **【科研与工程思维】**：`coinflip(N)` 的小样本波动直接映射到深度学习中的 **Mini-batch 大小选择**与**测试集规模**：Batch Size 越小，单步梯度估计的抽样噪声越大；测试集样本越少，评估准确率的偶然波动也越大。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：在 Notebook 中写训练函数 `def trainModel():` 时，若函数内部不小心引用了未传入参数的**全局模型变量 `net` 或全局数据集 `data`**，代码虽能跑通，但极易在不同实验间产生隐蔽状态污染！规范做法是将 `model`、`train_loader`、`lr` 等全部作为**显式参数**传入函数。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L245 Global and local variable scopes (无独立 Notebook，按课程讲解完整还原)

import numpy as np

# 1. 局部作用域 vs 全局作用域演示
def funfun():
    x = 7       # 局部变量（函数结束即销毁）
    y = 10
    print('Inside funfun, local x =', x)

x = 3           # 全局变量
print('Before call, global x =', x)  # 3
funfun()                             # 7（无 return 时默认返回 None）
print('After call,  global x =', x)  # 3（全局变量未被修改）

# 2. 函数内读取全局变量
z = 13
def f2():
    print('Global z read inside f2 =', z)

f2()  # 13

# 3. 课后练习：模拟抛硬币 N 次并汇报正面百分比
def coinflip(N):
    propCoinFlips = np.mean( np.random.randn(N) > 0 )
    print(str(N) + ' coin flips had ' + str(100 * propCoinFlips) + '% heads.')

coinflip(4)       # 小样本：抽样变异性极大
coinflip(20)
coinflip(10000)   # 大样本：稳定收敛至 50% 附近
```

#### ✅ 复习速记

- 函数内创建的变量属**局部作用域**（结束即销毁），函数外创建的属**全局作用域**（函数内可读）。
- 无 `return` 的函数默认返回 `None`；避免在函数内使用与全局变量相同的变量名。
- 样本量 `N` 越大，**抽样变异性（Sampling Variability）** 越小，统计估计越接近真实期望。

---

<a id="l246"></a>
### L246. Copies and referents of variables（变量引用、浅拷贝与深拷贝 `deepcopy`）

> 🎬 **课程直达**：[Udemy L246](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855926) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：05:45 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / 高频面试 / PyTorch实战）

#### 📌 核心内容详解

1. **Python 赋值的真相：引用（Reference）而非拷贝（Copy）**：
   - 执行 `a = [4, 3]; b = a` 后修改 `b[0] = 5`，结果 **`a` 也变成了 `[5, 3]`**！
   - **底层机制**：Python 中的 `=` 赋值不会在内存中复制新数据，只是给**同一块内存地址**起了一个新别名（就像「Michael」和「Mike」指向同一个人）。通过内置函数 `id(a)` 和 `id(b)` 可验证二者内存地址完全一致。

```text
直接赋值 b = a（共享同一内存对象）:        深拷贝 b = copy.deepcopy(a)（独立副本）:
  a ──┐                                     a ──► [4, 3]  (id: 0x1001)
      ├──► [4, 3]  (id: 0x1001)
  b ──┘                                     b ──► [5, 3]  (id: 0x2099)
  改 b[0] = 5 会同步篡改 a！                 改 b[0] = 5 完全不影响 a！
```

2. **创建副本的两种层级：浅拷贝 vs 深拷贝（及 NumPy/PyTorch 视图陷阱）**：
   - **浅拷贝（Shallow Copy：`b = a[:]` 或 `b = a.copy()`）**：对 Python `list` 会创建新的外层列表对象（`id(a) != id(b)`），适合元素全为不可变对象的一维列表；但**仅复制第一层引用**——若列表中嵌套了可变对象（如 `a = [[1, 2], [3, 4]]`），修改 `b[0][0] = 99` 仍会同步篡改 `a[0][0]`！且 `[:]` 不支持不可切片的 `dict` 或自定义类对象。
   - **极易踩坑：NumPy / PyTorch 切片是视图（View）而非拷贝！** 对 `np.ndarray` 或 `torch.Tensor` 执行 `b = a[:]` 返回的是**共享底层数据内存的视图**，修改 `b[0] = 5` 会直接改写原数组 `a`！NumPy 创建独立副本必须用 **`a.copy()`**，PyTorch 必须用 **`a.clone()`**（或 `a.detach().clone()`）。
   - **通用终极方案 `copy.deepcopy()`**：导入标准库 `import copy`，调用 `b = copy.deepcopy(a)`，无论对象是字典、嵌套列表、矩阵还是深度学习模型实例，都能递归创建**完全独立的深拷贝**。
3. **为什么深度学习高频使用 `copy.deepcopy`？**：
   - 在训练神经网络时，我们经常需要在验证集准确率达到历史最高点时**保存最佳模型权重快照**，或对比训练前后的权重变化。如果直接赋值 `best_weights = model.state_dict()`，后续训练更新权重时会把 `best_weights` 一并改掉！必须使用 `copy.deepcopy(model.state_dict())`。

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：在 Python 中，对可变对象执行 `b = a` 只是**绑定引用别名**，不是拷贝！需要独立副本时，统一使用 **`copy.deepcopy(a)`** 最安全。

> 🎯 **【高频面试】**：面试必考「Python 赋值、浅拷贝（`copy.copy` / `[:]`）与深拷贝（`copy.deepcopy`）的区别」：赋值共享同一对象；浅拷贝只复制外层容器，内部嵌套可变对象仍共享引用；深拷贝递归复制所有层级，彻底隔离内存。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **Early Stopping 经典大坑**：保存最优模型状态字典时，**千万不要写** `best_dict = model.state_dict()`，必须写 `best_dict = copy.deepcopy(model.state_dict())`！
> 2. **PyTorch 张量独立拷贝**：对单个张量创建不共享内存的新副本，应使用 `b = a.clone()`（或 `a.detach().clone()` 切断计算图梯度追踪）。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L246 Copies and referents of variables (无独立 Notebook，按课程讲解完整还原)

import copy

# 1. 直接赋值 = 只是创建引用别名（共享同一内存地址）
a = [4, 3]
b = a
b[0] = 5
print('a =', a, '| b =', b)              # a = [5, 3] | b = [5, 3]
print('Same id?', id(a) == id(b))        # True

# 2. 列表切片拷贝 [:] 创建浅拷贝（一维不可变元素安全；嵌套可变对象仍共享内层引用！）
a = [4, 3]
b = a[:]
b[0] = 5
print('a =', a, '| b =', b)              # a = [4, 3] | b = [5, 3]
print('Same id?', id(a) == id(b))        # False（注意：若 a 为 NumPy 数组，a[:] 是共享内存的视图，需用 a.copy()）

# 3. 通用深拷贝 copy.deepcopy()（适用于字典、嵌套结构、类实例、PyTorch state_dict）
dict_a = {'q': 1, 'w': 2}
dict_b = copy.deepcopy(dict_a)
dict_b['q'] = 999
print('dict_a =', dict_a)                # {'q': 1, 'w': 2}（未受影响）
print('dict_b =', dict_b)                # {'q': 999, 'w': 2}
print('Same id?', id(dict_a) == id(dict_b))  # False
```

#### ✅ 复习速记

- `b = a` 仅复制指针引用（`id(a) == id(b)`），修改 `b` 会直接篡改 `a`。
- 简单一维列表可用 `a[:]` / `a.copy()` 做浅拷贝，NumPy 数组用 `a.copy()`（切片是共享内存的视图），字典/嵌套结构/模型对象一律用 `copy.deepcopy(a)`。
- PyTorch 保存最优权重务必用 `copy.deepcopy(model.state_dict())`。

---

<a id="l247"></a>
### L247. Classes and object-oriented programming（类、面向对象编程与梯度消失/爆炸初体验）

> 🎬 **课程直达**：[Udemy L247](https://www.udemy.com/course/deeplearning_x/learn/lecture/27855928) ｜ 📂 **所属章节**：Section 29: Python intro: Functions ｜ ⏱️ **时长**：18:46 ｜ 🏷️ **重要程度**：⭐⭐⭐⭐⭐（核心必背 / PyTorch实战 / 高频面试）

#### 📌 核心内容详解

1. **面向对象编程（OOP）的核心隐喻**：
   - **Class（类）= 蓝图 / 饼干模具（Cookie Cutter）**：定义对象应该拥有哪些**属性（Attributes，即变量）** 和**方法（Methods，即函数）**。
   - **Instance（实例）= 具体对象 / 烤出的单块饼干（Individual Cookie）**：根据同一个类模板可以创建多个彼此独立、状态各异的实例（如 `m1`、`m2`）。
2. **Python 类的标准语法与核心特殊方法**：
   - **类定义与继承**：`class model(object):`（在后续 PyTorch 中，所有自定义神经网络都采用继承写法 `class MyNet(nn.Module):`）。
   - **构造函数 `__init__(self, ...)`**：实例化时自动执行，将传入的局部参数绑定到 `self.xxx` 上，使其成为跨方法共享的**实例属性**（因为 `numlayers` 等形参仅在 `__init__` 局部作用域内有效，必须挂在 `self` 上才能被其他方法访问）。
   - **`self` 参数**：类内几乎所有方法的第一个参数必须是 `self`，代表「当前这个实例本身」；调用方法时（如 `m1.howManyUnits()`）由 Python 自动隐式传入，无需手动填写。
   - **字符串魔术方法 `__str__(self)`**：定义调用 `str(m1)` 或 `print(m1)` 时返回的可读描述文本（如 `f'This is a {self.name} architecture.'`）。
3. **对象内部状态持久化（模拟模型训练）**：
   - 调用 `m1.trainTheModel(2.5)` 会原地更新 `self.weights += x`；只要不重新实例化 `m1`，每次调用该方法都会在**上一次更新后的权重基础上继续累积**——这正是神经网络在训练循环中持续迭代优化内部权重的底层机制！
4. **课后练习 `model2` 与深度学习核心难题预演**：
   - 将标量权重升级为 `layers × units` 的高斯随机权重矩阵 `self.weights = np.random.randn(numlayers, numunits)`；
   - 将训练方法升级为仿射变换 `self.weights = self.weights * x + y`（呼应人工神经元的核心计算 `w × x + b`）。
   - **惊艳的深度学习直觉实验**：
     - 反复传入 `x = 2, y = 3`（乘数 `> 1`）：权重迅速膨胀至极大值 → 预演 **Exploding Gradients（梯度爆炸）**；
     - 反复传入 `x = 0.5, y = 0`（乘数 `< 1`）：权重不断衰减趋近于 `0` → 预演 **Vanishing Gradients（梯度消失）**！

```text
类与实例结构（直接对标后续 PyTorch nn.Module）:
class model2(object):                  <-- 蓝图（PyTorch 中继承 nn.Module）
 ├── __init__(self, layers, units, name)   初始化属性：self.weights = randn(layers, units)
 ├── howManyUnits(self)                    读取属性：self.layers * self.units
 ├── trainTheModel(self, x, y)             更新状态：self.weights = self.weights * x + y
 └── __str__(self)                         返回可读描述字符串
```

#### 💡 重点标记 · 科研与工程思维 · 避坑指南

> 🔥 **【核心重点】**：本节是整个 Python 入门模块通向 PyTorch 深度学习的**最关键桥梁**！PyTorch 中几乎所有自定义网络都遵循固定范式：继承 `nn.Module` → 在 `__init__` 中定义各层属性（`self.fc1 = ...`）→ 在 `forward(self, x)` 中定义前向计算。

> 💡 **【科研与工程思维】**：Mike 巧妙地用两行极简代码 `self.weights = self.weights * x + y` 提前直观展示了深度网络最致命的两大数值病态——**梯度消失（乘子 `< 1` 连乘归零）** 与**梯度爆炸（乘子 `> 1` 连乘发散）**。这解释了为什么深层网络需要合理权重初始化（Xavier/Kaiming）、BatchNorm 与残差连接（ResNet）。

> ⚠️ **【PyTorch / 深度学习避坑指南】**：
> 1. **类方法忘记写 `self`**：定义类内方法时漏写第一个参数 `self`（如 `def forward(x):`），调用时会触发经典的 `TypeError: forward() takes 1 positional argument but 2 were given`。
> 2. **修改类定义后必须重新实例化**：如 Mike 在视频中演示的，给类新增了 `__str__` 方法并重新运行 `class` 单元格后，**旧实例 `m1` 不会自动获得新方法**，必须重新执行 `m1 = model(...)` 创建新实例！
> 3. **类属性 vs 实例属性（共享可变类属性陷阱）**：在 `__init__` 中通过 `self.xxx` 绑定的是**实例属性**（每个实例独享）；直接写在 `class` 体内、`__init__` 之外的变量是**类属性**（被该类所有实例共享）。**切忌将可变对象（如 `history = []`）定义为类属性**，否则 `m1.history.append(...)` 会直接污染 `m2.history`！而通过实例重新赋值（`m1.attr = new_val`）只会在 `m1` 上新建同名实例属性并遮蔽类属性，不会修改类属性本身。

#### 💻 官方 PyTorch / Python 核心代码

```python
# 对应官方视频演示: L247 Classes and object-oriented programming (无独立 Notebook，按课程讲解完整还原)

import numpy as np

# 1. 基础类演示：属性、__init__、方法与 __str__
class model(object):
    def __init__(self, numlayers, numunits, name):
        self.layers  = numlayers
        self.units   = numunits
        self.name    = name
        self.weights = 1

    def howManyUnits(self):
        totalUnits = self.layers * self.units
        print(f'There are {totalUnits} units in the model.')

    def trainTheModel(self, x):
        self.weights += x
        return self.weights

    def __str__(self):
        return f'This is a {self.name} architecture.'

m1 = model(2, 5, 'CNN')
m1.howManyUnits()                # There are 10 units in the model.
print(m1.trainTheModel(2.5))     # 3.5（状态持久化）
print(m1.trainTheModel(2.5))     # 6.0（在上次基础上继续累积）
print(str(m1))                   # This is a CNN architecture.

# 2. 课后练习：随机权重矩阵 + 仿射更新（预演梯度爆炸与梯度消失）
class model2(object):
    def __init__(self, numlayers, numunits, name):
        self.layers  = numlayers
        self.units   = numunits
        self.name    = name
        # 权重矩阵 shape: [numlayers, numunits]
        self.weights = np.random.randn(numlayers, numunits)

    def howManyUnits(self):
        totalUnits = self.layers * self.units
        print(f'There are {totalUnits} units in the model.')

    def trainTheModel(self, x, y):
        # 类似神经元仿射变换 w * x + b
        self.weights = self.weights * x + y

    def __str__(self):
        return f'This is a {self.name} architecture.'

m2 = model2(2, 3, 'ModelX')
print('Initial weights:\n', m2.weights)

# 乘子 > 1：权重不断放大（类比 Exploding Gradients）
m2.trainTheModel(2, 3)
print('After exploding step (x=2, y=3):\n', m2.weights)

# 乘子 < 1 且 y=0：权重不断衰减趋近于 0（类比 Vanishing Gradients）
for _ in range(5):
    m2.trainTheModel(0.5, 0)
print('After vanishing steps (x=0.5, y=0):\n', m2.weights)
```

#### ✅ 复习速记

- `class` 是蓝图，`instance` 是对象；`__init__` 初始化实例属性，所有类方法首个参数必须是 `self`，`__str__` 定义字符串打印格式。
- 类实例通过 `self.xxx` 在多次方法调用间维持内部状态（对应神经网络权重更新）；修改类定义后需重新实例化。
- 反复连乘 `> 1` 导致数值爆炸（类比梯度爆炸），反复连乘 `< 1` 导致数值归零（类比梯度消失）。


---

> [📚 返回总复习手册](../MikeXCohen_深度学习深度理解_完整复习手册.md) ｜ [⬅️ 上一章：第 14 章](./14_第14章_深度学习伦理与进阶路线.md) ｜ [➡️ 下一章：第 16 章](./16_第16章_Python流程控制文本绘图与彩蛋.md)

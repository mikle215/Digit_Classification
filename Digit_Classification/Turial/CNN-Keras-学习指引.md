# CNN + Keras 手写数字识别 学习指引

> 配套 Notebook：`Code/introduction-to-cnn-keras-0-997-top-6.ipynb`
> 作者：Yassine Ghouzam, PhD ——「Introduction to CNN Keras - Acc 0.997 (top 8%)」
> 任务：在 Kaggle MNIST（Digit Recognizer）数据集上，用一个 5 层卷积神经网络识别 0~9 手写数字，验证集准确率可达 99.67%。

---

## 0. 这份指引怎么用

这份文档把 Notebook 拆成 **「数据准备 → 搭建 CNN → 训练与调优 → 评估 → 预测提交」** 五个阶段，逐段讲解：
- **每一段代码在做什么**
- **为什么要这样做（背后的原理）**
- **关键参数能不能改、改了会怎样**
- **动手练习 / 自测问题**

建议你：先通读本指引一遍，再打开 Notebook **逐 cell 运行并对照本文**，最后完成文末的「进阶练习」。

---

## 1. 全局认知：先看懂整体流程

整个 Notebook 的主干就一句话：

```
原始 CSV (每行 784 个像素 + 1 个标签)
   → 归一化 (0~255 → 0~1)
   → 重塑成图片 (784 → 28×28×1)
   → 标签 one-hot 编码 (3 → [0,0,0,1,0,0,0,0,0,0])
   → 划分训练集/验证集
   → 喂给 CNN 训练
   → 评估 (准确率曲线 / 混淆矩阵 / 错误分析)
   → 对测试集预测 → 生成提交文件
```

**网络结构**（作者自己的速记）：
```
In -> [[Conv2D->relu]*2 -> MaxPool2D -> Dropout]*2 -> Flatten -> Dense -> Dropout -> Out
```

记住这张图，后面所有代码都是在填充它的细节。

---

## 2. 环境与依赖

```python
import pandas as pd          # 读 CSV、处理表格
import numpy as np           # 数值/矩阵运算
import matplotlib.pyplot as plt   # 画图
import seaborn as sns        # 更漂亮的统计图

from sklearn.model_selection import train_test_split   # 划分数据集
from sklearn.metrics import confusion_matrix           # 混淆矩阵

from keras.utils.np_utils import to_categorical        # one-hot 编码
from keras.models import Sequential                    # 顺序模型
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D
from keras.optimizers import RMSprop                   # 优化器
from keras.preprocessing.image import ImageDataGenerator  # 数据增强
from keras.callbacks import ReduceLROnPlateau          # 学习率衰减
```

```python
np.random.seed(2)   # 固定随机种子，保证结果可复现
```

> ⚠️ **版本提示**：这是 2017 年的老 Notebook，用的是 **独立 keras + TensorFlow 1.x**。
> 如果你用现在的 TensorFlow 2.x，导入方式要改成：
> ```python
> from tensorflow.keras.utils import to_categorical
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D
> from tensorflow.keras.optimizers import RMSprop
> from tensorflow.keras.preprocessing.image import ImageDataGenerator
> from tensorflow.keras.callbacks import ReduceLROnPlateau
> ```
> 另外 TF2.x 里 `ReduceLROnPlateau` 的 `monitor='val_acc'` 要写成 `'val_accuracy'`。

**🎯 自测**：为什么要固定随机种子？（提示：复现实验、对比不同超参时排除随机性干扰。）

---

## 3. 阶段一：数据准备（Data Preparation）

### 3.1 加载数据

```python
train = pd.read_csv("../input/train.csv")   # 42000 行，每行 = 1 标签 + 784 像素
test  = pd.read_csv("../input/test.csv")     # 28000 行，每行 = 784 像素（无标签）

Y_train = train["label"]                      # 取出标签列
X_train = train.drop(labels=["label"], axis=1) # 删掉标签列，剩下纯像素
del train                                      # 释放内存
```

- 每张图是 28×28=784 个像素，被「拍扁」成一行存在 CSV 里。
- `Y_train` 是答案（0~9），`X_train` 是图像像素。

```python
sns.countplot(Y_train)
Y_train.value_counts()
```
画各数字的数量分布，结果显示 10 个数字数量大致均衡（3795~4684）。

> **为什么要看分布？** 如果某个类别样本特别少（类别不平衡），模型会偏向多数类，评估也会失真。这里均衡，所以后面可以放心随机划分。

### 3.2 检查缺失值

```python
X_train.isnull().any().describe()
test.isnull().any().describe()
```
确认没有缺失/损坏像素（结果全是 `False`）。真实项目里这一步能帮你提前发现脏数据。

### 3.3 归一化（Normalization）

```python
X_train = X_train / 255.0
test    = test / 255.0
```

- 像素值范围 0~255 → 缩放到 0~1。
- **为什么？** ① 减小光照差异影响；② 数值小，梯度更稳定，**CNN 收敛更快**。

### 3.4 重塑形状（Reshape）

```python
X_train = X_train.values.reshape(-1, 28, 28, 1)
test    = test.values.reshape(-1, 28, 28, 1)
```

- 把一行 784 个数 → 还原成 `(28, 28, 1)` 的图片。
- `-1` 表示「这一维自动算」（即样本数）。
- 最后的 `1` 是**通道数**：MNIST 是灰度图，只有 1 个通道；如果是彩色 RGB 图，就是 `(28, 28, 3)`。
- **Keras 的 Conv2D 要求输入必须带通道维**，所以这一步不能省。

### 3.5 标签 one-hot 编码

```python
Y_train = to_categorical(Y_train, num_classes=10)
# 例：2 -> [0,0,1,0,0,0,0,0,0,0]
```

- 把数字标签变成「概率向量」形式。
- **为什么？** 最后一层用 softmax 输出 10 个类别的概率，配合 `categorical_crossentropy` 损失函数，标签也必须是同样的 10 维向量。

### 3.6 划分训练集 / 验证集

```python
random_seed = 2
X_train, X_val, Y_train, Y_val = train_test_split(
    X_train, Y_train, test_size=0.1, random_state=random_seed)
```

- 90% 训练，10% 验证（约 4200 张图）。
- **验证集的作用**：训练时模型「没见过」的数据，用来诚实地评估泛化能力、判断是否过拟合。
- 因为数据均衡，随机划分即可；**若不均衡，应加 `stratify=Y_train`** 做分层抽样。

```python
plt.imshow(X_train[0][:,:,0])   # 可视化一张图，直观感受数据
```

**🎯 自测**：
1. 为什么 `reshape` 最后要加一维 `1`？
2. one-hot 编码和直接用数字标签，分别配什么损失函数？（`categorical_crossentropy` vs `sparse_categorical_crossentropy`）

---

## 4. 阶段二：搭建 CNN（核心）

### 4.1 模型定义

```python
model = Sequential()

# ---- 第一组卷积块：32 个 5×5 滤波器 ----
model.add(Conv2D(filters=32, kernel_size=(5,5), padding='Same',
                 activation='relu', input_shape=(28,28,1)))
model.add(Conv2D(filters=32, kernel_size=(5,5), padding='Same',
                 activation='relu'))
model.add(MaxPool2D(pool_size=(2,2)))
model.add(Dropout(0.25))

# ---- 第二组卷积块：64 个 3×3 滤波器 ----
model.add(Conv2D(filters=64, kernel_size=(3,3), padding='Same',
                 activation='relu'))
model.add(Conv2D(filters=64, kernel_size=(3,3), padding='Same',
                 activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), strides=(2,2)))
model.add(Dropout(0.25))

# ---- 分类头：展平 + 全连接 ----
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))
```

逐层理解（**这是整个 Notebook 最该吃透的部分**）：

| 层 | 作用 | 通俗理解 |
|----|------|----------|
| **Conv2D（卷积）** | 一组可学习的滤波器扫过整张图，提取特征 | 像一个个「特征探测器」，找边缘、笔画、转角等 |
| **relu 激活** | `max(0, x)`，引入非线性 | 让网络能拟合复杂模式，否则多层等于一层线性 |
| **MaxPool2D（池化）** | 每 2×2 区域取最大值，下采样 | 降维省算力，并带来一点平移不变性、抗过拟合 |
| **Dropout** | 训练时随机「丢弃」一部分神经元 | 强迫网络分散学习，防止过拟合 |
| **Flatten** | 把多维特征图拉成 1D 向量 | 把「图像特征」交给后面的全连接分类器 |
| **Dense（全连接）** | 普通神经网络层，做最终分类 | 综合所有特征，输出判断 |
| **softmax** | 输出 10 个类别的概率（和为 1） | 「我有 92% 把握这是 7」 |

**设计思路**：
- 卷积滤波器数量逐渐增多（32 → 64）：浅层学简单特征（边缘），深层学复杂特征（形状）。
- 每个卷积块后接 `MaxPool + Dropout`：边降维边正则化。
- 全连接层后用更大的 `Dropout(0.5)`：全连接参数最多，最容易过拟合。

> **`padding='Same'`** 表示卷积后图像尺寸不变（边缘补零），方便堆叠多层。

### 4.2 优化器与学习率退火

```python
optimizer = RMSprop(lr=0.001, rho=0.9, epsilon=1e-08, decay=0.0)

model.compile(optimizer=optimizer,
              loss="categorical_crossentropy",
              metrics=["accuracy"])
```

三件套：
- **损失函数 `categorical_crossentropy`**：衡量预测概率和真实标签的差距（多分类专用）。
- **优化器 `RMSprop`**：负责一步步调整网络参数，让损失下降。比朴素 SGD 收敛更快、更稳。
- **评估指标 `accuracy`**：只用于看效果，不参与训练。

**学习率退火（关键技巧）**：

```python
learning_rate_reduction = ReduceLROnPlateau(
    monitor='val_acc',   # 监控验证准确率（TF2.x 改成 'val_accuracy'）
    patience=3,          # 连续 3 个 epoch 没提升就动手
    verbose=1,
    factor=0.5,          # 学习率减半
    min_lr=0.00001)      # 学习率下限
```

- **原理**：学习率（LR）= 优化器每一步迈多大。前期大步快走（快），后期小步慢挪（准，能逼近全局最优）。
- 这个回调会在「验证准确率卡住 3 轮」时**自动把学习率减半**，兼顾速度与精度。

```python
epochs = 1        # ⚠️ 想要 99.67% 准确率，请改成 30
batch_size = 86   # 每次喂 86 张图更新一次参数
```

> 📌 Notebook 为了演示把 `epochs` 设成 1/2。**真正训练请设 30 左右。**

### 4.3 数据增强（Data Augmentation）—— 涨分关键

```python
datagen = ImageDataGenerator(
        rotation_range=10,      # 随机旋转 ±10 度
        zoom_range=0.1,         # 随机缩放 ±10%
        width_shift_range=0.1,  # 随机水平平移 ±10% 宽度
        height_shift_range=0.1, # 随机垂直平移 ±10% 高度
        horizontal_flip=False,  # 不水平翻转
        vertical_flip=False)    # 不垂直翻转
datagen.fit(X_train)
```

- **思想**：对训练图做「小幅旋转/缩放/平移」，人为造出更多样本，模拟不同人书写的差异，让模型更鲁棒、更不易过拟合。
- **为什么不翻转？** 数字翻转会改变含义（6↔9、2、5 等对称问题），翻转后标签就错了。
- **效果对比（作者数据）**：
  - 不用数据增强：准确率 **98.11%**
  - 用数据增强：准确率 **99.67%** ← 差距巨大！

```python
history = model.fit_generator(
    datagen.flow(X_train, Y_train, batch_size=batch_size),
    epochs=epochs,
    validation_data=(X_val, Y_val),
    verbose=2,
    steps_per_epoch=X_train.shape[0] // batch_size,
    callbacks=[learning_rate_reduction])
```

- `fit_generator` + `datagen.flow`：每个 batch 实时生成「增强过的」图片来训练。
- `callbacks=[learning_rate_reduction]`：把学习率退火挂上去。

> 💡 **TF2.x 提示**：`fit_generator` 已废弃，直接用 `model.fit(datagen.flow(...), ...)` 即可。

**🎯 自测**：
1. 为什么 Dropout、数据增强都能「防过拟合」？它们的机制有什么不同？
2. 如果把 `rotation_range` 调到 90 度，准确率会怎样？为什么？

---

## 5. 阶段三：评估模型

### 5.1 训练 / 验证曲线

```python
fig, ax = plt.subplots(2,1)
ax[0].plot(history.history['loss'], label="Training loss")
ax[0].plot(history.history['val_loss'], label="validation loss")
ax[1].plot(history.history['acc'], label="Training accuracy")
ax[1].plot(history.history['val_acc'], label="Validation accuracy")
```

- 看两条曲线判断**过拟合 / 欠拟合**：
  - 训练 loss 下降但验证 loss 上升 → **过拟合**。
  - 两者都高、都降不下去 → **欠拟合**。
- 本例中验证准确率 ≥ 训练准确率，说明**没有过拟合**，模型训练得很好。

### 5.2 混淆矩阵（Confusion Matrix）

```python
Y_pred = model.predict(X_val)
Y_pred_classes = np.argmax(Y_pred, axis=1)  # 概率向量 → 预测数字
Y_true = np.argmax(Y_val, axis=1)           # one-hot → 真实数字
confusion_mtx = confusion_matrix(Y_true, Y_pred_classes)
plot_confusion_matrix(confusion_mtx, classes=range(10))
```

- 混淆矩阵：第 `i` 行第 `j` 列 = 「真实是 i，被预测成 j」的数量。
- 对角线 = 预测正确；非对角线 = 各种错误。
- 作者发现：模型偶尔把 **4 错认成 9**（曲线圆滑时确实难分）。

### 5.3 错误分析（很有价值的习惯）

```python
errors = (Y_pred_classes - Y_true != 0)   # 找出所有预测错的样本
# ... 计算「预测标签概率 - 真实标签概率」的差值 delta
# ... 按 delta 排序，挑出模型「最自信却错得最离谱」的 Top 6
display_errors(most_important_errors, X_val_errors, Y_pred_classes_errors, Y_true_errors)
```

- 思路：不只看错了多少，还要看**错得最严重的是哪些**（模型很自信但答错）。
- 作者结论：这 6 个错例里，有些连人都会看错（比如很像 4 的 9、很像 0 的 9），说明模型并不离谱。

> 💡 **学习要点**：错误分析是提升模型最实用的手段之一。看懂模型「在哪栽跟头」，才知道下一步怎么改进（加数据、调结构、针对性增强）。

---

## 6. 阶段四：预测与提交

```python
results = model.predict(test)           # 对 28000 张测试图预测
results = np.argmax(results, axis=1)     # 概率 → 数字
results = pd.Series(results, name="Label")

submission = pd.concat(
    [pd.Series(range(1,28001), name="ImageId"), results], axis=1)
submission.to_csv("cnn_mnist_datagen.csv", index=False)
```

- 生成 Kaggle 要求的两列格式：`ImageId, Label`。
- `index=False` 避免多写一列 pandas 索引。

---

## 7. 核心概念速查表（背下来）

| 概念 | 一句话理解 |
|------|-----------|
| 归一化 | 把像素压到 0~1，让训练更快更稳 |
| one-hot | 把类别标签变成概率向量，配 softmax |
| 卷积 Conv2D | 用滤波器扫图提取局部特征 |
| ReLU | 引入非线性，`max(0,x)` |
| 池化 MaxPool | 下采样，省算力 + 抗过拟合 |
| Dropout | 随机丢神经元，防过拟合 |
| Flatten | 多维特征图拉成 1D 向量 |
| softmax | 输出各类别概率，和为 1 |
| 交叉熵损失 | 衡量预测概率与真实标签的差距 |
| RMSprop | 高效的参数优化算法 |
| 学习率退火 | 卡住就降学习率，先快后准 |
| 数据增强 | 小幅变换造新样本，最关键的涨分手段 |
| 混淆矩阵 | 看清各类别错在哪 |

---

## 8. 动手练习（由易到难）

1. **跑通基线**：把 `epochs` 改成 30，完整训练一遍，看能否复现 ~99.6% 准确率。
2. **消融实验**：注释掉所有 `Dropout`，对比验证曲线，观察过拟合现象。
3. **数据增强对比**：关掉 `datagen`，直接用 `model.fit(X_train, Y_train, ...)`，对比有无增强的准确率差距。
4. **调结构**：尝试把第二组卷积滤波器从 64 改成 128，或加一组卷积块，观察效果与训练时间变化。
5. **换优化器**：把 `RMSprop` 换成 `Adam`，对比收敛速度。
6. **打印结构**：运行 `model.summary()`，数一数每层的输出形状和参数量，理解数据如何在网络中流动。
7. **迁移到 TF2.x**：按本文第 2、4 节的提示，把整个 Notebook 改写成现代 `tensorflow.keras` 版本并跑通。

---

## 9. 学习路线建议

- **第 1 天**：通读本指引 + 跑通 Notebook（epochs=1，先跑通流程）。
- **第 2 天**：吃透「阶段二：搭建 CNN」，能凭记忆画出网络结构并解释每层作用。
- **第 3 天**：epochs=30 完整训练，做练习 2、3（消融实验），亲眼看到 Dropout 和数据增强的威力。
- **第 4 天**：做练习 4~7，尝试改进模型并迁移到 TF2.x。
- **进阶**：学习 Batch Normalization、更深的网络（如 ResNet 思想）、集成多个模型（ensemble）来冲击 99.7%+。

---

## 10. 延伸阅读

- Keras 官方文档：https://keras.io
- 卷积可视化理解：CS231n（斯坦福）卷积神经网络课程
- Kaggle「Digit Recognizer」竞赛页面（数据集来源）
- 关键词搜索：CNN、Convolution、Pooling、Dropout、Data Augmentation、Cross Entropy

---

> 📝 **总结一句话**：这个 Notebook 是入门 CNN 的「黄金范例」——结构清晰、技巧实用（数据增强 + 学习率退火 + Dropout），把它彻底吃透，你就掌握了图像分类的完整工作流。

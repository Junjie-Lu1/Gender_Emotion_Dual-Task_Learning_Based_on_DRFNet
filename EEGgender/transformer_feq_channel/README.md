# Transformer Freq Channel - 性别预测实验

## 一、实验概述

本实验基于SEED-IV脑电数据集，使用级联Transformer模型进行被试性别预测。

**核心特点**：
- **任务**：二分类（男性/女性）
- **模型架构**：级联Transformer（频段→通道）
- **验证方式**：留一被试交叉验证（LOSO）
- **数据处理**：时间点展开（每个时间点作为独立样本）

---

## 二、文件结构

```
transformer_feq_channel/
├── config.py                    # 实验配置参数
├── transformer_feq_channel.py   # 主实验脚本（模型定义+训练）
├── weight/                      # 模型权重保存目录
│   └── best_model_test_subject_{N}.pth  # 各折最佳模型
└── README.md                    # 本说明文档
```

---

## 三、模型架构

### GenderCascadeFreqChannel

级联结构：**频段维度 → 通道维度**

```
输入: (batch, 62, 5)  # 62通道 × 5频段
    │
    ├── 频段编码器 (Freq Encoder)
    │   ├── Linear: 62 → d_model
    │   ├── Positional Encoding (可学习)
    │   └── TransformerEncoder (3层)
    │
    ├── 通道编码器 (Channel Encoder)
    │   ├── Linear: n_freq → d_model
    │   ├── Positional Encoding (可学习)
    │   └── TransformerEncoder (1层)
    │
    └── 分类器 (Classifier)
        ├── Linear: d_model² → unified_dim
        ├── Linear: unified_dim → 64
        ├── ELU + Dropout
        ├── Linear: 64 → 1
        └── Sigmoid
    │
输出: (batch, 1)  # 性别概率
```

### 设计思路

1. **频段编码器**：首先在频段维度上进行自注意力计算，学习不同频段之间的关系
2. **通道编码器**：然后在通道维度上进行自注意力计算，学习不同通道之间的空间关系
3. **级联方式**：通过permute操作实现维度转换，依次处理两个维度

---

## 四、配置参数

### config.py 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `learning_rate` | 0.001 | 学习率 |
| `batch_size` | 512 | 批次大小 |
| `epochs` | 50 | 训练轮数 |
| `dropout` | 0.4 | Dropout比例 |
| `weight_decay` | 5e-4 | 权重衰减 |
| `random_seed` | 42 | 随机种子 |
| `d_model` | 45 | Transformer隐藏维度 |
| `nhead` | 5 | 注意力头数 |
| `num_layers` | 2 | Transformer层数 |
| `dim_feedforward` | 128 | 前馈网络维度 |
| `unified_dim` | 180 | 统一投影维度 |
| `log_dir` | 'logs' | 日志目录 |
| `weight_dir` | 'transformer_feq_channel/weight' | 权重保存目录 |

---

## 五、数据处理

### 数据加载流程

```python
def load_seediv_data_expanded(base_path, subjects, sessions, feature_key='de_LDS'):
    """
    加载SEED-IV数据并按时间点展开
    
    Returns:
        features: (N, 62, 5) - N个样本，62通道，5频段
        gender_labels: (N,) - 性别标签 (0=男, 1=女)
        subject_ids: (N,) - 被试ID
    """
```

### 数据特点

- **输入格式**：每个时间点作为一个独立样本
- **特征维度**：62通道 × 5频段（DE特征）
- **标准化**：未进行标准化（原始DE值）
- **样本数量**：约 15被试 × 3session × 24trial × ~200时间点

### 被试性别分布

| 性别 | 被试编号 |
|------|----------|
| 男性 (0) | 1, 2, 6, 7, 12, 13 |
| 女性 (1) | 3, 4, 5, 8, 9, 10, 11, 14, 15 |

---

## 六、训练流程

### LOSO交叉验证

```
for test_subject in [1, 2, ..., 15]:
    训练集 = 其他14个被试的所有样本
    测试集 = 当前被试的所有样本
    
    训练模型 → 保存最佳权重 → 记录准确率
```

### 训练细节

- **损失函数**：BCELoss（二元交叉熵）
- **优化器**：Adam
- **梯度裁剪**：max_norm=1.0
- **早停条件**：验证准确率达到100%

### 输出文件

1. **权重文件**：`weight/best_model_test_subject_{N}.pth`
2. **日志文件**：`logs/transformer_feq_channel.log`

---

## 七、运行方式

### 环境要求

```
Python >= 3.8
PyTorch >= 1.8
scipy
numpy
scikit-learn
```

### 执行命令

```bash
cd EEGgender/transformer_feq_channel
python transformer_feq_channel.py
```

### 预期输出

```
Using device: cuda
==================================================
当前配置参数 (Transformer Freq Channel):
==================================================
learning_rate:          0.001
batch_size:             512
...
==================================================

加载数据...
总样本数: XXXXX
特征形状: (XXXXX, 62, 5)  (N, 62, 5)
性别分布 - Male: XXXXX, Female: XXXXX

留一被试交叉验证 (LOSO): 15 折

======================================================================
Experiment: Cascade (频段→通道)
======================================================================
  [Cascade_Freq_Channel] Fold 1/15 ...
  ...

======================================================================
LOSO CROSS-VALIDATION RESULTS SUMMARY
======================================================================
Cascade_Freq_Channel: Mean = 0.XXXX ± 0.XXXX, Max = 0.XXXX, Min = 0.XXXX
```

---

## 八、与其他实验的关系

本实验属于EEGgender项目的子实验之一，对应原`gender_prediction_loso.py`中的**实验5**：

| 实验编号 | 实验名称 | 说明 |
|----------|----------|------|
| - | - | ... |
| 5 | Cascade Freq→Channel | 本实验（频段→通道级联） |
| - | - | ... |

---

## 九、注意事项

1. **数据路径**：需要确保 `EEGgender/SEED-IV/eeg_feature_smooth/` 目录存在且包含数据

2. **GPU要求**：推荐使用GPU加速训练

3. **日志文件**：训练日志以追加模式写入，不会覆盖历史记录

4. **权重保存**：每折训练完成后自动保存最佳模型权重

5. **依赖关系**：
   - 依赖父目录的 `subject_gender.py`（被试性别信息）
   - 使用本目录的 `config.py`（实验配置）

---

## 十、模型参数量

约 **X,XXX,XXX** 个参数（首次运行时会打印具体数量）

---

如有问题，请参考代码注释或联系项目维护者。

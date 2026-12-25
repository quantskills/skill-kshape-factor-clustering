# K-Shape Factor Clustering

简体中文 | [English](README.en.md)

`skill-kshape-factor-clustering` 使用训练期 IC 与 layer-spread 的标准化曲线，通过共享整数时间位移的双通道形状距离、多次初始化和迭代形状中心提取，识别走势形态相近的因子簇，并选择原始真实代表因子。

## 适用边界

- 适合关注时间序列形状、允许整体提前或滞后但不关注绝对幅度的因子去冗余。
- 要求规则且共同的 Train 日期网格；不适合不规则采样或幅度本身是核心信息的场景。
- IC 与 spread 必须使用同一个 lag，避免两个评价通道被独立扭曲。
- 对齐、中心提取、聚类和代表选择全部限制在 Train，不得跨越 Train/Valid 边界。

## 技术流程

```mermaid
flowchart LR
 A[Train IC / spread] --> B[校验、方向统一]
 B --> C[逐因子逐通道 z-score]
 C --> D[FFT 联合互相关]
 D --> E[选择共享整数 lag]
 E --> F[零填充曲线对齐]
 F --> G[逐通道 SVD 形状中心]
 G --> H{分配稳定?}
 H -->|否| D
 H -->|是| I[选择最佳稳定 restart]
 I --> J[真实代表因子与审计产物]
```

## 输入契约

输入为 CSV 或 Parquet 长表：

| 列 | 必需 | 含义 |
|---|---:|---|
| `date` | 是 | 规则曲线日期 |
| `factor` | 是 | 稳定候选因子 ID |
| `ic` | 是 | 每日因子 IC |
| `layer_spread` | 是 | 每日多空层收益差 |
| `layer_N` | 否 | 用于稳健质量评分的分层收益 |

默认拒绝非法日期、重复 `(date,factor)`、非有限值和不完整曲线；`--impute-missing` 显式允许按因子/通道使用 Train 中位数填补。Train 平均 IC 为负时统一翻转 IC 与 spread，并反转可选层序。

## 标准化和双通道形状距离

对每个因子、每个通道沿时间标准化：

```text
Z[i,t,c] = (X[i,t,c] - mean_t X[i,t,c]) / std_t(X[i,t,c], ddof=0)
```

若 IC 与 spread 两个通道同时为常量，无法定义形状并明确失败。实现通过 FFT 计算目标中心与候选曲线在全部整数 lag 下的联合互相关：

```text
SBD(i,center) = clip(1 - max_lag NCC_joint(i,center,lag), 0, 2)
```

同一个 lag 同时移动 IC 与 spread。正 lag 表示将因子曲线向右移动以对齐中心；越界位置用零填充，不进行循环回绕。零填充可能使短样本的边界区域信息减少。

## 形状中心与迭代

每次 restart：

1. 从原始标准化曲线中选择 K 个初始中心；
2. 计算每个因子到所有中心的形状距离和共享 lag；
3. 按最小距离分配簇；
4. 若出现空簇，本次初始化失败，不伪造簇；
5. 对每簇成员按 lag 做零填充对齐；
6. 各通道中心化后通过薄 SVD 提取主导右奇异向量；
7. 固定中心符号并重新标准化；
8. 直到标签不再变化或达到最大迭代数。

程序只接受至少一次达到稳定标签的 restart，并在稳定解中选择平方距离目标最小者。所有 restart 均未稳定时明确失败。

## 代表因子与诊断

最终每个因子记录：

- `assigned_lag`：相对其形状中心的共享整数位移；
- `distance_to_shape_centroid`：到所属形状中心的距离；
- `cluster`、`cluster_size`、稳健质量、簇内中心性和代表标记。

每簇按照：

```text
selection_score = 0.80 * robust_train_quality + 0.20 * shape_distance_centrality
```

选择原始真实代表因子。形状中心是诊断数组，不会作为下游因子。

## 参数

| 参数 | 含义 |
|---|---|
| `--curves` | Train 曲线 CSV/Parquet |
| `--n-clusters` | 目标簇数，可重复传入 |
| `--n-init` | 随机初始化次数，默认 3 |
| `--max-iter` | 每次初始化最大迭代，默认 50 |
| `--manifest` | 可选冻结候选清单 |
| `--impute-missing` | 显式启用 Train 中位数填补 |
| `--random-state` | 初始化复现种子 |
| `--train-start / --train-end` | 闭区间 Train 边界 |

## 输出产物

| 产物 | 用途 |
|---|---|
| `ranked_factor_set.json` | QuantSkills 标准代表因子集 |
| `cluster_assignments.csv` | 簇、lag、中心距离、质量和代表 |
| `train_shapes.npy` | 标准化双通道 Train 曲线 |
| `shape_centroids.npy` | K 个双通道形状中心 |
| `train_distance.npy` | 对称因子形状距离矩阵 |
| `method_metadata.json` | restart、迭代、稳定状态、目标值和对齐规则 |
| `audit_receipt.json` | 时间、参数、数量和 SHA256 |
| `factor_order.json` | NPY 数组对应因子顺序 |

## 数值不变量和失败策略

形状距离矩阵必须有限、非负、对称、对角为零且值域在 `[0,2]`。以下情况明确失败：

- 因子双通道均为常量；
- `n_init` 或 `max_iter` 非正；
- K 超出可用因子数；
- 所有 restart 都出现空簇或未达到稳定标签；
- 输入曲线审计失败；
- 输出目录非空或位于 Skill 源目录。

固定输入、K、初始化次数、迭代上限和随机种子后，结果应确定性复现。

## 复杂度与限制

- FFT 互相关避免逐 lag 直接卷积，但每轮仍需因子到 K 个中心的匹配。
- 每次中心更新还需成员对齐和逐通道 SVD。
- 复杂度随因子数、K、Train 长度、restart 和迭代数增长。
- 零填充不是循环平移，边界可能影响短曲线。
- 标准化会删除均值和尺度信息，只保留形状。
- 这是明确声明的“双通道共享 lag K-Shape 变体”，不能假定与所有外部 K-Shape 库逐位一致。

完整算法见 [算法说明](references/algorithm.md)。

## 研究披露

- 数据来源：仅使用公开、用户提供或已获授权的因子曲线并记录血缘。
- 假设：披露规则日期网格、方向统一、共享 lag、零填充和标准化。
- 参数：保存 K、restart、迭代上限、种子、Train 边界和缺失策略。
- 限制：披露边界效应、幅度丢失、局部最优和样本依赖。
- 风险边界：仅用于量化研究与教育，不构成投资建议或收益保证。

## 可运行实现

```bash
python -m pip install -r requirements.txt
python scripts/run_kshape.py \
  --curves /path/to/train_curves.csv \
  --n-clusters 20 \
  --n-init 3 \
  --max-iter 50 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31 \
  --random-state 7
python -m pytest -q
```

## 入口与状态

- `SKILL.md`：权威 Skill 指令和 QuantSkills frontmatter。
- `references/algorithm.md`：共享 lag、对齐、中心提取与收敛。
- `references/protocol.md`：时间边界、输入审计和输出验收。
- Catalog：`02.factor-selection`
- Validation：`runnable`
- License：`GPL-3.0-only`


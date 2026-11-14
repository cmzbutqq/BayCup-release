# 事件驱动型投资分类及套利策略分析系统

基于Fama-French三因子模型的事件强度与广度分析系统，用于量化分析特定事件对股票组合的影响。

## 功能特性

- ✅ 基于Fama-French三因子模型计算异常收益率（AR）
- ✅ 动态确定事件窗口终点（基于平稳性检验）
- ✅ 计算事件强度序列（平均绝对异常收益率）
- ✅ 计算事件广度序列（受影响股票数量）
- ✅ 实现6个核函数从多维度刻画事件冲击（信号质量、不对称性、尾部风险、一致性、持续性）
- ✅ 有效信号窗口和分层回退逻辑，保证计算稳健性
- ✅ 事件过滤：自动排除B_E(1) < 10的事件
- ✅ 特征提取：提取五类特征（全局、平均、峰值、波动、高级稳定性特征）
- ✅ 聚类分析：支持PCA降维和K-Means聚类
- ✅ 第二轮分析：基于已有核函数结果进行特征提取、聚类和分布拟合
- ✅ 概率分布拟合：对聚类结果进行事件发生和持续时间分布拟合
- ✅ 分布拟合可视化：为每个聚类类别自动生成分布拟合图表（直方图+KDE+拟合曲线+数学公式）
- ✅ 聚类评估工具：计算轮廓系数、肘部法则可视化、PCA载荷矩阵分析
- ✅ 三维PCA可视化：支持PC1、PC2、PC3三维散点图展示
- ✅ 支持流通市值和总市值加权的三因子模型
- ✅ 支持命令行和Python API两种使用方式
- ✅ **第二问：波动率预测模型**：基于GJR-GARCH模型的波动率预测，支持基准模型和多因子扩展模型，按事件类别分别建模
- ✅ **第十节波动模型优化**：针对不同事件簇实现差异化优化策略（时滞效应、移动平均、交互项、核函数PCA）
- ✅ **第十一章节替代投资组合方法**：针对事件簇1和2，支持使用绝对收益率投资组合重新建模，避免多空抵消问题
- ✅ **第三问：事件驱动型投资策略**：完整的事件驱动型投资策略系统，包括监督分类模型、变量预测、波动率计算、策略优化和回测系统
- ✅ **实测功能**：支持未来事件的完整分析流程，包括事件分析、特征提取、聚类预测、波动率预测和投资组合收益率计算，自动生成结构化报告

## 安装

项目使用 `uv` 管理依赖和虚拟环境。

```bash
# 安装依赖
uv sync
```

## 使用方法

### 单个事件分析

```bash
uv run python -m baycup.analyze \
    --stock-codes "600000.SH,000001.SZ" \
    --start-date "2024-12-01" \
    --end-date "2025-01-15"
```

**可选参数**（所有参数都有合理默认值）：
- `--output`: 输出文件路径（默认：`output/event_analysis.csv`）
- `--output-format`: 输出格式（`csv` 或 `json`，默认：`csv`）
- `--estimation-window`: 三因子模型估计窗口长度（默认：252个交易日）
- `--initial-window-length`: 初始预测终点相对起点的长度（默认：30个交易日）
- `--stability-test-window`: 平稳性检验滑动窗口长度（默认：30个交易日）
- `--factor-type`: 三因子类型（`circulating` 或 `total`，默认：`circulating`）

完整参数说明：

```bash
uv run python -m baycup.analyze --help
```

### 批量事件分析

从JSON文件批量分析多个事件：

```bash
uv run python -m baycup.batch \
    --events-json events.json
```

**可选参数**（所有参数都有合理默认值）：
- `--output-dir`: 输出目录（默认：`output/events`）
- `--estimation-window`: 三因子模型估计窗口长度（默认：252个交易日）
- `--initial-window-length`: 初始预测终点相对起点的长度（默认：30个交易日）
- `--stability-test-window`: 平稳性检验滑动窗口长度（默认：30个交易日）
- `--factor-type`: 三因子类型（`circulating` 或 `total`，默认：`circulating`）
- `--sigma-min`: 最小噪音水平，用于核函数1的稳健性处理（默认：0.005）
- `--sigma-min-cross`: 截面最小标准差，用于核函数3的稳健性处理（默认：0.001）
- `--B-min`: 有效信号窗口最小样本数（默认：5）
- `--min-breadth-filter`: 事件过滤的最小广度阈值，B_E(1) < 该值的事件将被过滤（默认：10）

**注意**：批量分析会为每个事件自动生成图表，无需额外参数。

JSON文件格式：
```json
[
    ["事件开始日期", "预计结束日期", ["股票代码1", "股票代码2", ...], "事件描述"],
    ...
]
```

**股票代码格式**：
- 深圳证券交易所：`.SZ` 后缀（如：`000001.SZ`）
- 上海证券交易所：`.SH` 后缀（如：`600000.SH`, `688256.SH`）
- 格式必须与 `events.json` 和交易数据文件中的格式一致

**注意**：如果预计结束日期超过数据集最晚日期（当前为2025-10-31），会自动使用数据集最晚日期。

批量分析会生成：
- `output/events/event_01_YYYYMMDD.csv` - 每个事件的详细结果
- `output/events/event_01_YYYYMMDD_plot.png` - 每个事件的组合图表（强度+广度）
- `output/events/event_01_YYYYMMDD_plot_separated.png` - 每个事件的分离图表（强度、广度分开展示）
- `output/events/all_events_combined.csv` - 所有事件合并结果
- `output/events/events_summary.csv` - 事件摘要统计

**图表说明**：
- 每个事件分析完成后会自动生成两个图表文件
- 组合图表：强度和广度在同一个图表中，使用双Y轴显示
- 分离图表：强度和广度分别在上下两个子图中展示，更清晰地显示各自的趋势

### 第二轮分析：特征提取与聚类

基于第一轮分析的核函数结果，进行特征提取、聚类分析和概率分布拟合。一条命令即可完成完整分析（包括所有评估结果）：

```bash
uv run python -m baycup.second_round_analyzer \
    --events-dir output/events \
    --output-dir output/second_round
```

**参数说明**：
- `--events-dir`: 事件结果目录（默认：`output/events`）
- `--output-dir`: 输出目录（默认：`output/second_round`）
- `--min-event-id`: 最小事件ID（可选，用于筛选特定范围的事件）
- `--max-event-id`: 最大事件ID（可选）
- `--pca-variance-threshold`: PCA解释方差阈值（默认：0.95）
- `--n-clusters`: 聚类数量（默认：4）
- `--no-pca`: 不使用PCA降维（直接使用原始特征进行聚类）
- `--no-compute-metrics`: 跳过计算聚类评估指标（默认：启用，会自动生成轮廓系数和肘部法则图）
- `--k-min`: 轮廓系数分析的K值范围最小值（默认：2）
- `--k-max`: 轮廓系数分析的K值范围最大值（默认：10）
- `--skip-pca-loadings`: 跳过PCA载荷矩阵分析（默认：自动生成PCA载荷矩阵热力图和统计信息）

**输出文件**：
- `features.csv`: 所有事件的特征矩阵（包含20个特征，不包括已移除的market_synchronicity）
- `clustering_results.csv`: 带聚类标签的特征矩阵
- `pca_visualization.png`: PCA降维后的三维可视化图（PC1, PC2, PC3）
- `clustering_stats.txt`: 聚类统计信息
- `distribution_fits.json`: 每个聚类的事件发生和持续时间分布拟合结果
- `distribution_occurrence_cluster_{cluster_id}.png`: 事件发生概率分布可视化图表（每个聚类一张）
- `distribution_duration_cluster_{cluster_id}.png`: 事件持续时间概率分布可视化图表（每个聚类一张）
- `clustering_metrics.json`: 聚类评估指标（轮廓系数和Inertia，默认生成）
- `silhouette_scores.json/txt`: 轮廓系数结果（默认生成）
- `elbow_method.png`: 肘部法则图（K=2到9，默认生成）
- `elbow_method_data.json`: Inertia数据（默认生成）
- `pca_loadings_matrix.csv`: PCA载荷矩阵（默认生成）
- `pca_loadings_heatmap.png`: PCA载荷矩阵热力图（默认生成）
- `pca_loadings_stats.json`: PCA载荷矩阵统计信息（默认生成）

**注意**：
- 运行第二轮分析时，如果输出目录存在旧内容，会自动备份为带时间戳的ZIP文件（保存在父目录），然后清空输出目录
- 分布拟合可视化图表自动包含数学公式（PDF）、拟合参数和统计信息，使用SimHei字体确保中文正确显示

**特征说明**：
第二轮分析提取20个特征，分为五类：全局与规模特征（3个）、平均性质特征（6个）、峰值特征（5个）、波动特征（2个）、高级稳定性特征（4个）。详细说明请参考 [规格说明书](docs/done-specs.md)。

**分布拟合与可视化**：
对每个聚类类别自动拟合事件发生概率分布和事件持续概率分布，并生成可视化图表。每个聚类会生成两张图表：
- **事件发生概率分布图**：显示事件间隔时间的分布（直方图+KDE+指数分布拟合曲线+数学公式）
- **事件持续时间概率分布图**：显示影响窗口长度的分布（直方图+KDE+韦伯/对数正态/指数分布拟合曲线+数学公式）

图表包含拟合参数、统计信息和分布数学公式，使用SimHei字体确保中文正确显示。详细说明请参考 [规格说明书](docs/done-specs.md)。


### 聚类评估工具

独立的聚类评估工具，用于计算轮廓系数、绘制肘部法则图和PCA载荷矩阵：

```bash
# 计算轮廓系数和Inertia
uv run python -m baycup.clustering_analysis silhouette \
    --features-file output/second_round/features.csv \
    --output-dir output/second_round

# 绘制肘部法则图（固定使用K=2到9）
uv run python -m baycup.clustering_analysis elbow \
    --features-file output/second_round/features.csv \
    --output-dir output/second_round

# 绘制PCA载荷矩阵热力图
uv run python -m baycup.clustering_analysis pca-loadings \
    --features-file output/second_round/features.csv \
    --output-dir output/second_round

# 执行所有分析
uv run python -m baycup.clustering_analysis all \
    --features-file output/second_round/features.csv \
    --output-dir output/second_round
```

**参数说明**：
- `command`: 要执行的命令（`silhouette`、`elbow`、`pca-loadings`、`all`）
- `--features-file`: 特征文件路径（默认：`output/second_round/features.csv`）
- `--output-dir`: 输出目录（默认：`output/second_round`）
- `--k-min`: K值范围最小值（轮廓系数默认：2，肘部法则固定为2）
- `--k-max`: K值范围最大值（轮廓系数默认：10，肘部法则固定为9）
- `--use-pca`: 使用PCA降维后的特征
- `--pca-variance-threshold`: PCA解释方差阈值（默认：0.95）
- `--n-components`: PCA载荷矩阵要显示的主成分数量（默认：使用variance_threshold确定）

**输出文件**：
- `clustering_metrics.json`: 包含轮廓系数和Inertia的完整数据
- `silhouette_scores.json`: 向后兼容的轮廓系数文件
- `silhouette_scores.txt`: 文本格式的轮廓系数结果
- `elbow_method.png`: 肘部法则图
- `elbow_method_data.json`: Inertia数据及下降率
- `pca_loadings_matrix.csv`: 载荷矩阵数据
- `pca_loadings_heatmap.png`: 载荷矩阵热力图
- `pca_loadings_stats.json`: PCA载荷矩阵统计信息

### 第二问：波动率预测模型

基于GJR-GARCH模型的波动率预测系统，支持按事件类别分别建模，自动选择最优模型。

#### 前提条件

运行第二问分析前，需要先完成：
1. 第一问的批量事件分析（生成 `output/events/` 目录下的结果）
2. 第二轮分析（生成 `output/second_round/clustering_results.csv`）

#### 使用方法

```bash
uv run python -m baycup.volatility_analyzer \
    --events-json events.json \
    --clustering-results output/second_round/clustering_results.csv \
    --events-dir output/events \
    --output-dir output/volatility_models
```

**参数说明**：
- `--events-json`: 事件定义JSON文件路径（必需）
- `--clustering-results`: 聚类结果CSV文件路径（必需）
- `--events-dir`: 第一问事件结果目录（必需）
- `--output-dir`: 输出目录（默认：`output/volatility_models`）
- `--market-structure-code`: 市场规模统计口径编码（默认：`"5"`）
- `--interbank-maturity`: 银行间拆借期限类别（默认：`"1d"`）
- `--criterion`: 模型选择准则（`aic` 或 `bic`，默认：`aic`）
- `--disable-optimization`: 禁用第十节优化策略（默认：启用）
- `--features-csv`: 特征矩阵CSV文件路径（用于加载全局特征，默认：`output/second_round/features.csv`）
- `--enable-alternative-approach`: 启用第十一章节的替代投资组合方法（仅针对事件簇1和2，默认：启用）

**输出文件**：
- `panel_data_cluster_{cluster_id}.csv`: 每个聚类类别的面板数据
- `model_results_cluster_{cluster_id}.json`: 每个聚类类别的模型结果（包含优化结果、完整参数、条件波动率、诊断统计等）
- `pca_loadings_cluster_{cluster_id}.csv`: PCA载荷矩阵（如果进行了PCA分析）
- `model_summary.csv`: 模型汇总表（包含所有类别的模型信息和优化摘要）
- `model_summary.txt`: 模型摘要文本（包含优化策略摘要）
- `plots/cluster_{cluster_id}_optimization_comparison.png`: 优化尝试对比图（如果有优化结果）
- `plots/cluster_{cluster_id}_parameters_comparison.png`: 模型参数对比图
- `plots/cluster_{cluster_id}_alternative_comparison.png`: 替代方法对比图（仅聚类1和2）
- `plots/cluster_{cluster_id}_conditional_volatility.png`: 条件波动率序列图
- `plots/cluster_{cluster_id}_residuals_diagnostics.png`: 残差诊断图
- `sequences/cluster_{cluster_id}/`: 时间序列数据目录（条件波动率和标准化残差序列）
- `reports/cluster_{cluster_id}_report.html`: HTML可视化报告（包含所有信息、图表和数据链接）

**模型说明**：
- 系统会为每个聚类类别分别估计基准模型（GJR-GARCH-JD）和多个扩展模型（GJR-GARCH-X）
- 扩展模型包括：事件强度、核函数、市场指标、组合特征等X因子
- 基于AIC/BIC自动选择最优模型
- **第十节优化策略**：针对不同事件簇自动应用差异化优化策略
  - **事件簇0**：时滞效应、移动平均平滑、核函数信号质量
  - **事件簇1和2**：交互项构造、核函数PCA分析（所有因子相对于收益率序列滞后一期，并乘以本事件昨日的市场冲击 ε_{t-1}^2）
- **第十一章节替代方法**（默认启用，可使用 `--enable-alternative-approach false` 禁用）：针对事件簇1和2，使用绝对收益率投资组合重新建模并与基准模型对比
  - 对盈利股票做多，对亏损股票做空，统一使用绝对收益率
  - **中心化处理**：按Event_ID分组对绝对收益率序列进行去均值处理，满足GARCH模型对残差均值为零的要求（建模.md 596-597行）
    - 每个事件的序列均值自动变为0
    - 保留原始序列到`Portfolio_Return_Original`列，便于对比分析
    - 簇1强制要求：必须启用中心化处理，确保遵循建模.md的设计要求
  - 自动对比替代模型与基准模型的AIC/BIC、参数等指标
  - 生成模型选择建议
- 支持稳健的错误处理，即使部分模型失败也能继续分析

**技术特性**：
- 自动数据缩放以改善优化器收敛
- 自动处理数据拼接断点（JumpDummy变量）
- 整合事件特征和市场环境指标作为X因子
- 支持等权重投资组合构建
- **面板数据缓存**：自动检测并加载已有面板数据，避免重复构建
- **事件边界处理**：滞后变量和移动平均不跨事件边界
- **PCA分析**：排除Kernel_3，处理缺失值，保存载荷矩阵
- **因子滞后处理**：事件簇1和2的优化中，所有因子（交互项和PCA主成分）都相对于收益率序列滞后一期
- **市场冲击处理**：事件簇1和2的优化中，所有因子在滞后后都需要乘以本事件昨日的市场冲击 ε_{t-1}^2（事件第一天乘以0，不跨事件边界）
- **替代投资组合方法**：支持绝对收益率投资组合构建，避免多空抵消问题，适用于事件簇1和2的波动率建模
- **中心化处理**：对绝对收益率序列按Event_ID分组进行去均值处理，确保每个事件的序列均值为0，满足GARCH模型要求

### 第三问：事件驱动型投资策略

完整的事件驱动型投资策略系统，包括监督分类模型、变量预测、波动率计算、投资策略优化和回测系统。

#### 前提条件

运行第三问分析前，需要先完成：
1. 第一问的批量事件分析（生成 `output/events/` 目录下的结果）
2. 第二轮分析（生成 `output/second_round/clustering_results.csv`）
3. 第二问波动率分析（生成GARCH参数，保存在 `GARCH参数.json` 根目录）

#### 使用方法

```bash
# 完整流程（训练模型 + 新策略回测，默认参数）
uv run python -m baycup.third_round_analyzer --action all

# 仅训练模型（默认参数）
uv run python -m baycup.third_round_analyzer --action train

# 仅执行回测（新策略，默认）
uv run python -m baycup.third_round_analyzer --action backtest

# 使用原策略回测
uv run python -m baycup.third_round_analyzer --action backtest --use-original-strategy

# 网格化回测（12种参数组合）
uv run python -m baycup.third_round_analyzer --action backtest --grid-backtest

# 生成测试集事件（需要先有events_summary.csv）
uv run python -m baycup.third_round_analyzer --generate-test-events

# 完整流程（包含所有选项）
uv run python -m baycup.third_round_analyzer --action all --grid-backtest --generate-test-events --no-skip-train-if-exists
```

**参数说明**：
- `--action`: 执行的操作（all/train/backtest，默认：all）
- `--events-json`: 事件JSON文件路径（默认：events.json）
- `--events-dir`: 事件结果目录路径（默认：output/events）
- `--clustering-results`: 聚类结果CSV文件路径（默认：output/second_round/clustering_results.csv）
- `--models-dir`: 模型文件目录（默认：output/third_round/models）
- `--output-dir`: 输出目录（默认：output/third_round）
- `--model-type`: 模型类型（xgboost/lightgbm，默认：xgboost）
- `--use-grid-search`: 启用网格搜索进行超参数优化（默认：False，使用默认超参数，符合建模设计第十八节）
- `--no-skip-train-if-exists`: 强制重新训练（默认：如果模型已存在则跳过训练）
- `--events-summary`: events_summary.csv文件路径（默认：output/events/events_summary.csv，用于加载测试集事件，B_E(1) >= 6 且 < 10）
- `--grid-backtest`: 启用网格化回测模式（对训练集和测试集分别进行12种参数组合的回测）
- `--generate-test-events`: 重新分析测试集事件并保存到`output/test_events`目录
- `--use-original-strategy`: 使用原策略（简单符号判断方法）进行回测（默认：使用新策略，收益预测模型，符合建模设计第十八节）

**注意**：
- 默认使用新策略（收益预测模型）进行回测，符合建模设计第十八节要求
- 使用`--use-original-strategy`可切换到原策略（简单符号判断方法）
- 网格化回测模式（`--grid-backtest`）会覆盖默认回测，对训练集和测试集分别进行12种参数组合的回测

**输出文件**：
- **模型训练输出**（`output/third_round/models/`）：
  - `classifier_{model_type}.pkl`: 分类器模型文件
  - `classifier_metrics_{model_type}.json`: 分类器评估指标（包含训练准确率、交叉验证准确率等）
  - `intensity_predictor_{model_type}.pkl`: 强度预测器模型文件
  - `intensity_metrics_{model_type}.json`: 强度预测器评估指标
  - `return_predictor_{model_type}.pkl`: 收益预测模型文件（新建模设计第十八节）
  - `return_metrics_{model_type}.json`: 收益预测模型评估指标（新建模设计第十八节）
  - `test_metrics_{model_type}.json`: 测试集评估结果（如果提供了events_summary.csv）

- **回测输出**（`output/third_round/`）：
  - `backtest_summary.csv`: 回测结果汇总表（原策略）
  - `backtest_details.json`: 详细回测结果（包含每个事件的持仓、交易记录等）
  - `backtest_summary_stats.json`: 汇总统计指标
  - `backtest_analysis.json`: 完整的分析结果（按聚类、按时间、收益分布、交易行为、风险指标等）
  - `backtest_report.html`: HTML可视化报告（包含所有分析结果和图表）
- **新策略回测输出**（`output/third_round/backtest_with_return_prediction/`，默认策略）：
  - `train/backtest_summary.csv`: 训练集回测结果汇总表
  - `train/backtest_details.json`: 训练集详细回测结果
  - `train/backtest_summary_stats.json`: 训练集汇总统计指标
  - `test/backtest_summary.csv`: 测试集回测结果汇总表（如果有测试集且数据加载成功）
  - `test/backtest_details.json`: 测试集详细回测结果（如果有测试集且数据加载成功）
  - `test/backtest_summary_stats.json`: 测试集汇总统计指标（如果有测试集且数据加载成功）
  - **注意**：测试集回测需要`output/test_events`目录中存在测试集事件数据，系统会自动从该目录加载测试集事件数据

- **网格化回测输出**（`output/third_round/grid_backtest/`）：
  - `train/grid_backtest_summary_train.csv`: 训练集网格化回测结果汇总（12种参数组合）
  - `train/grid_backtest_report_train.md`: 训练集网格化回测报告（包含最佳参数组合分析）
  - `train/grid_results_train.json`: 训练集详细结果（JSON格式）
  - `test/grid_backtest_summary_test.csv`: 测试集网格化回测结果汇总（如果有测试集）
  - `test/grid_backtest_report_test.md`: 测试集网格化回测报告（如果有测试集）
  - `test/grid_results_test.json`: 测试集详细结果（JSON格式）

**功能说明**：
- **监督分类模型**：基于18个早期特征（前3天数据）预测事件聚类标签（0, 1, 2）
  - **过拟合控制**：降低模型复杂度（减少树的数量和深度），增加正则化（L1/L2），增加子采样和特征采样
  - **超参数调优**：默认不使用网格搜索（符合建模设计第十八节），使用默认超参数
- **Event_Intensity预测器**：针对簇0事件，预测平均强度值
  - **过拟合控制**：与分类器相同的复杂度降低策略
  - **超参数调优**：默认不使用网格搜索（符合建模设计第十八节），使用默认超参数
- **收益预测模型**（新建模设计第十八节）：使用XGBoost回归模型预测事件收益率
  - **训练数据**：训练集的97个事件
  - **因变量**：事件第四天（t₀+3）到窗口结束的平均日收益率
  - **自变量**：18个早期特征（F1-F18）
  - **聚类调整**：根据聚类类别调整预测收益率（聚类0: ×1.2, 聚类1: ×0.8, 聚类2: ×1.1）
  - **超参数调优**：不使用网格搜索，使用默认超参数
- **数据集划分**：新的划分方法（已替代时间分割）
  - **训练集**：聚类结果中的所有事件（97个事件，事件集内的事件）
  - **测试集**：从`events_summary.csv`中筛选的事件（B_E(1) >= 6 且 < 10）
- **波动率递归预测**：根据预测的聚类标签，使用对应的GARCH模型递归预测波动率
- **策略优化**：均值-方差-CVaR优化
  - **权重约束**：权重和在[0.5, 1.0]之间（允许持有现金）
  - **交易成本**：固定为0.05%（0.0005），在StrategyOptimizer和Backtester中显式设置
  - **CVaR约束**：可配置（默认3%）
- **回测系统**：完整的事件驱动交易工作流，包括止损机制（可配置，默认-8%）
  - **默认策略**：使用收益预测模型（新建模设计第十八节）
  - **原策略**：使用简单符号判断方法（可通过`--use-original-strategy`启用）
- **回测分析**：生成综合的分析报告，包括按聚类、按时间、收益分布、交易行为、风险指标等维度的统计
- **网格化回测**：支持超参数网格化回测（12种参数组合）
  - L_max取值：`[5%, 3%, 2%, 1.5%]`（对应`[-0.05, -0.03, -0.02, -0.015]`）
  - 交易成本c取值：`[0.05%, 0.1%, 0.2%]`（对应`[0.0005, 0.001, 0.002]`）
  - 分别对训练集和测试集进行网格化回测
  - 自动识别最佳参数组合（基于总收益率、平均夏普比率、最小平均最大回撤等指标）
  - 生成详细的网格化回测报告（Markdown格式），包含所有参数组合的结果对比

**技术特性**：
- **类型安全**：所有模块都实现了严格的类型检查和转换，使用`safe_float()`方法统一处理
- **健壮性**：自动处理非交易日、缺失数据、聚类标签3等边界情况
- **真实收益率**：回测系统使用真实的等权重组合收益率（通过`PanelDataBuilder.build_portfolio_returns_for_event()`构建），而不是使用intensity（绝对值）作为代理，确保回测结果真实反映策略表现

**重要修复**：
- **修复100%胜率问题**（v4.4）：将回测系统中使用intensity（绝对值）作为收益率代理的代码替换为使用真实的等权重组合收益率
  - 修复前：使用`intensity = mean(|AR|)`作为收益率，导致所有收益率都是非负的，胜率100%
  - 修复后：使用真实的等权重组合收益率`R_{p,t} = (1/N) * Σ R_{i,t}`，收益率包含正负值，胜率回归正常范围
  - 修复位置：`ThirdRoundAnalyzer.run_backtest()`和`ThirdRoundAnalyzer.prepare_events_for_backtest()`方法
- **错误处理**：详细的错误信息和堆栈跟踪，支持部分失败继续执行
- **过拟合控制**：通过降低模型复杂度、增加正则化、实施数据集划分（训练集和测试集分离）等方式防止过拟合

详细说明请参考 [规格说明书](docs/done-specs.md) 第14节。

### 实测功能

针对未来事件的完整分析流程，支持从事件JSON文件读取事件信息，自动完成事件分析、特征提取、聚类预测、波动率预测、投资组合收益率计算和策略优化，并生成结构化的分析报告。

**设计原则**：默认参数完全满足实测需求，用户通常无需指定任何参数即可使用。

**核心功能**：
- 事件分析和特征提取（18个前期特征）
- 聚类预测（支持自动预测或强制指定）
- 波动率预测（根据聚类类型使用不同的GARCH模型）
- 策略优化（根据波动率预测调整投资组合权重，考虑交易成本和CVaR约束）
- 生成完整的分析报告（JSON、CSV、可视化图表）

#### 前提条件

运行实测功能前，需要先完成：
1. 第三问的模型训练（生成 `output/third_round/models/` 目录下的模型文件）
2. 第二问波动率分析（生成GARCH参数，保存在 `documents/GARCH参数.json`）

#### 使用方法

```bash
# 最简使用方式（使用所有默认参数）
uv run python real_test.py

# 指定输出目录
uv run python real_test.py --output-dir output/real_test

# 指定事件文件
uv run python real_test.py --events-json test_events.json

# 自定义数据路径（通常不需要）
uv run python real_test.py \
  --stock-data-path "all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv" \
  --factor-data-path "三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv" \
  --risk-free-rate-path "无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv"

# 强制指定聚类（0/1/2）
uv run python real_test.py --force-cluster 0 --output-dir output/real_test_0
uv run python real_test.py --force-cluster 1 --output-dir output/real_test_1
uv run python real_test.py --force-cluster 2 --output-dir output/real_test_2
```

**参数说明**：
- `--events-json`: 事件JSON文件路径（默认：`test_events.json`）
- `--output-dir`: 输出目录（默认：`output/real_test`）
- `--stock-data-path`: 股票数据路径（可选，默认使用实测数据）
- `--factor-data-path`: 三因子数据路径（可选，默认使用实测数据）
- `--risk-free-rate-path`: 无风险利率路径（可选，默认使用实测数据）
- `--models-dir`: 模型文件目录（默认：`output/third_round/models`）
- `--garch-params-path`: GARCH参数JSON文件路径（默认：`documents/GARCH参数.json`）
- `--force-cluster`: 强制指定判别类型时判定的簇（0/1/2），默认None表示自动决定（默认：None）
  - 当指定此参数时，系统将使用指定的簇进行后续分析，而不是使用分类器自动预测
  - 不同聚类会产生不同的波动率预测，进而影响策略优化的结果

**输出文件**：
- `report.json`: 完整的分析结果（包含原始收益率和优化后收益率）
- `volatility_forecast.csv`: 波动率预测时间序列
- `portfolio_returns.csv`: 原始等权重投资组合收益率
- `optimized_portfolio_returns.csv`: 优化后的投资组合收益率（包含权重和CVaR信息）
- `figures/`: 可视化图表目录
  - 建议将不同参数的结果保存在不同目录（如：`output/real_test_0`、`output/real_test_1`、`output/real_test_2`），便于对比分析

**事件JSON格式**：

```json
["事件开始日期", "事件结束日期", ["股票代码1", "股票代码2", ...], "事件描述"]
```

示例：

```json
["2025-11-10", "2026-05-10", ["300785.SZ", "002315.SZ", ...], "事件描述文本"]
```

**输出文件**（`output/real_test/`）：
- `report.json`: JSON格式的完整分析报告
- `volatility_forecast.csv`: 波动率预测时间序列
- `portfolio_returns.csv`: 投资组合收益率时间序列
- `figures/early_features.png`: 前期特征条形图（F1-F18）
- `figures/volatility_forecast.png`: 波动率预测时序图
- `figures/portfolio_returns.png`: 投资组合收益率时序图

**功能说明**：
- **事件分析**：使用EventAnalyzer计算事件强度和广度（整个事件窗口）
  - **固定日期范围估计窗口**：使用固定日期范围（2024-01-01至2025-11-09）作为三因子模型估计窗口，符合实测建模文档要求
  - 所有股票使用相同的估计窗口日期范围，确保模型估计的一致性
- **特征提取**：提取18个前期特征（前3个交易日）
- **聚类预测**：使用训练好的分类器预测事件聚类标签（0/1/2），或使用`--force-cluster`参数强制指定
  - 默认行为：自动使用分类器预测聚类标签
  - 强制指定：通过`--force-cluster`参数指定簇（0/1/2），系统将基于指定的簇进行后续分析
  - 无论自动预测还是强制指定，都会计算并显示聚类概率分布（用于展示）
- **波动率预测**：根据聚类类型进行波动率预测
  - 聚类0：先预测Event_intensity，再预测波动率
  - 聚类1：直接使用基准GARCH模型
  - 聚类2：使用Interaction_4交互项
- **投资组合收益率**：构建等权重投资组合并计算收益率（预测窗口）
- **报告生成**：自动生成JSON报告、CSV数据文件和可视化图表

**默认数据路径**（实测功能专用）：
- 股票交易数据：`all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv`
- 三因子模型数据：`三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv`
- 无风险利率数据：`无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv`

**Python API使用**：

```python
from baycup.real_test_analyzer import RealTestAnalyzer
from baycup.real_test_report_generator import RealTestReportGenerator

# 最简使用方式：无需指定任何参数
analyzer = RealTestAnalyzer()
results = analyzer.analyze_from_json()

# 生成报告
report_generator = RealTestReportGenerator(output_dir="output/real_test")
report_files = report_generator.generate_report(results)

# 或手动指定事件信息
analyzer = RealTestAnalyzer()
results = analyzer.analyze_real_test_event(
    event_start_date="2025-11-10",
    event_end_date="2025-11-14",
    stock_codes=["300785.SZ", "002315.SZ", ...],
    force_cluster=None  # 可选：强制指定聚类标签（0/1/2），None表示自动预测
)
```

详细说明请参考 [规格说明书](docs/done-specs.md) 第15节。

### Python API使用

```python
from baycup.event_analyzer import EventAnalyzer

# 创建分析器
analyzer = EventAnalyzer()

# 计算事件强度与广度序列（使用默认参数）
result = analyzer.calculate_event_intensity_breadth(
    stock_codes=["600000.SH", "000001.SZ"],
    event_start_date="2024-12-01",
    event_estimated_end_date="2025-01-15",
)

# 如需自定义参数：
# result = analyzer.calculate_event_intensity_breadth(
#     stock_codes=["600000.SH", "000001.SZ"],
#     event_start_date="2024-12-01",
#     event_estimated_end_date="2025-01-15",
#     estimation_window=252,              # 默认：252
#     initial_window_length=30,           # 默认：30
#     stability_test_window=30,           # 默认：30
#     factor_type="circulating",         # 默认："circulating"
#     sigma_min=0.005,                   # 默认：0.005
#     sigma_min_cross=0.001,             # 默认：0.001
#     B_min=5,                           # 默认：5
# )

# 结果DataFrame包含以下列：
# - date: 交易日期
# - intensity: 事件影响强度
# - breadth: 事件影响广度
# - kernel_0 到 kernel_5: 6个核函数值

print(result.head())
```

## 输出格式

系统输出CSV或JSON格式的结果文件，包含以下字段：

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `date` | str | 交易日期（YYYY-MM-DD） |
| `intensity` | float | 事件影响强度 |
| `breadth` | int | 事件影响广度（受影响股票数量） |
| `kernel_0` | float | 基础核（强度×广度） |
| `kernel_1` | float | 标准化异常收益核（信号质量） |
| `kernel_2` | float | 分位数偏度核（稳健不对称性） |
| `kernel_3` | float | 峰度核（尾部风险） |
| `kernel_4` | float | 离散度核（一致性） |
| `kernel_5` | float | 持续性核（冲击惯性） |

详细定义和计算公式请参考 [规格说明书](docs/done-specs.md)。

## 项目结构

```
BayCup/
├── baycup/                    # 核心代码包
│   ├── __init__.py
│   ├── data_loader.py         # 数据加载模块（股票、三因子、无风险利率、市场规模、银行间拆借）
│   ├── data_preprocessor.py  # 数据预处理模块
│   ├── factor_model.py        # 三因子模型估计模块
│   ├── event_window.py        # 事件窗口确定模块
│   ├── event_analyzer.py      # 事件分析核心模块
│   ├── impact_kernels.py      # 核函数计算模块
│   ├── feature_extractor.py   # 特征提取模块
│   ├── event_clusterer.py     # 事件聚类模块（包含聚类评估方法）
│   ├── batch_analyzer.py      # 批量分析模块
│   ├── batch.py               # 批量分析命令行入口（别名）
│   ├── second_round_analyzer.py  # 第二轮分析模块（特征提取、聚类、分布拟合）
│   ├── clustering_analysis.py    # 聚类评估工具（轮廓系数、肘部法则、PCA载荷矩阵）
│   ├── distribution_fitter.py   # 概率分布拟合模块
│   ├── visualizer.py          # 可视化模块
│   ├── analyze.py             # 单个事件分析命令行入口
│   ├── portfolio_builder.py   # 投资组合构建模块（第二问）
│   ├── panel_data_builder.py  # 面板数据构建模块（第二问）
│   ├── gjr_garch_model.py     # GJR-GARCH模型实现（第二问）
│   ├── volatility_optimizer.py # 波动率模型优化模块（第二问第十节）
│   ├── volatility_visualizer.py # 波动率模型可视化模块（第二问）
│   ├── volatility_analyzer.py # 波动率分析主程序（第二问）
│   ├── garch_parameter_loader.py # GARCH参数加载器（第三问）
│   ├── early_feature_extractor.py # 早期特征提取器（第三问）
│   ├── classifier_trainer.py # 监督分类模型训练器（第三问）
│   ├── intensity_predictor.py # Event_Intensity预测器（第三问）
│   ├── volatility_forecaster.py # 波动率递归预测器（第三问）
│   ├── strategy_optimizer.py # 投资策略优化器（第三问）
│   ├── backtester.py # 回测系统（第三问）
│   ├── backtest_analyzer.py # 回测结果分析器（第三问）
│   ├── backtest_visualizer.py # 回测结果可视化器（第三问）
│   ├── backtest_report_generator.py # 回测报告生成器（第三问）
│   ├── grid_backtester.py # 网格化回测器（第三问）
│   ├── return_predictor.py # 收益预测模型（第三问）
│   ├── third_round_analyzer.py # 第三问主分析器
│   ├── real_test_analyzer.py # 实测分析器（实测功能）
│   └── real_test_report_generator.py # 实测报告生成器（实测功能）
├── docs/                      # 文档目录
│   ├── done-specs.md          # 已完成功能规格说明书（面向开发者）
│   └── todo-specs.md          # 待完成功能规格说明书（面向开发者）
├── documents/                 # 原始文档（只读）
├── output/                    # 输出目录
│   ├── events/                # 第一问批量分析结果
│   ├── second_round/          # 第二轮分析结果（特征、聚类、分布拟合）
│   ├── volatility_models/     # 第二问波动率模型结果
│   ├── third_round/           # 第三问结果（模型、回测）
│   └── real_test/             # 实测功能结果（报告、CSV、图表）
├── tests/                     # 测试代码
├── main.py                    # 主入口示例
├── real_test.py               # 实测功能主程序入口
├── pyproject.toml             # 项目配置
└── README.md                  # 本文件
```

## 核心算法

系统基于Fama-French三因子模型计算异常收益率，动态确定事件窗口，并计算事件强度与广度序列。系统实现6个核函数从多维度刻画事件冲击，并支持特征提取和聚类分析。

详细的算法原理、数学公式和实现细节请参考 [规格说明书](docs/done-specs.md)。

## 数据要求

系统需要以下数据文件：

### 第一问所需数据
- **股票交易数据**：`all_stock_data_2015-2025_sorted/all_stock_data_2015-2025_sorted.csv`
- **三因子模型数据**：`指标模型和无风险利率/三因子模型指标/三因子模型指标(日)沪深A股/STK_MKT_THRFACDAY.csv`
- **无风险利率数据**：`指标模型和无风险利率/无风险利率文件/TRD_Nrrate.csv`

### 第二问额外所需数据
- **日市场规模统计数据**：`日市场规模统计223317136(仅供南京财经大学使用)/TRD_MKStructD.csv`
- **银行间同业拆借数据**：`银行间同业拆借数据日度数据224153156(仅供南京财经大学使用)/CMMPI_Uimd.csv`

### 第三问额外所需数据
- **GARCH参数文件**：`documents/GARCH参数.json`（包含三个聚类的GARCH模型参数）

### 实测功能所需数据
- **股票交易数据**：`all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv`（实测专用）
- **三因子模型数据**：`三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv`（实测专用）
- **无风险利率数据**：`无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv`（实测专用）
- **事件文件**：`test_events.json`（根目录，实测事件JSON文件）
- **模型文件**：`output/third_round/models/`（分类器、强度预测器等）
- **GARCH参数文件**：`documents/GARCH参数.json`

**数据日期范围**：
- 回测功能：2015-11-02 至 2025-10-31
- 实测功能：2024-01-01 至 2025-11-14（实测数据）

详细的数据格式要求和说明请参考 [规格说明书](docs/done-specs.md)。

## 开发

```bash
# 运行测试
uv run pytest tests/

# 代码检查
uv run ruff check baycup/

# 类型检查
uv run mypy baycup/
```

## 参考资料

- [事件强度与广度分析系统规格说明书](docs/done-specs.md)
- [数学建模文档](documents/建模.md)
- [赛题要求](documents/题目.md)

## 许可证

本项目为竞赛作品，仅供学习和研究使用。


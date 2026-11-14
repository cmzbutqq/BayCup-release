# 事件强度与广度分析系统规格说明书

## 1. 文档概述

### 1.1 编写目的
本文档旨在明确事件驱动型投资分析系统的功能需求、接口规范、处理流程和技术要求，为系统开发提供清晰的指导。

### 1.2 适用范围
适用于"2025年大湾区杯粤港澳金融数学建模竞赛A题：事件驱动型投资分类及套利策略"中问题1、第二问和第三问的完整分析系统，包括事件分类与数学建模模块、波动率预测模型、事件驱动型投资策略等。

### 1.3 参考资料
- `documents/题目.md` - 赛题完整要求
- `documents/建模.md` - 数学建模框架
- `documents/沪深A股日交易数据数据简要说明.md` - 数据格式说明（如存在）
- `指标模型和无风险利率/三因子模型指标/三因子解释.txt` - 三因子模型说明
- `指标模型和无风险利率/无风险利率文件/TRD_Nrrate[DES][csv].txt` - 无风险利率说明

## 2. 需求概述

### 2.1 业务目标
基于Fama-French三因子模型，计算事件驱动投资中特定事件对股票组合的影响强度序列和广度序列，为后续的事件分类、价格波动预测和套利策略设计提供量化基础。

### 2.2 核心功能
根据输入的事件相关股票代码列表和事件时间窗口，自动：
1. 提取并处理所需的历史交易数据
2. 计算每只股票的异常收益率（AR）
3. 动态确定每只股票的事件窗口终点
4. 生成事件层面的强度序列和广度序列
5. 输出可分析的时间序列数据

### 2.3 使用场景
- **事件分析**：分析特定事件（如政策调整、行业监管、公司战略调整）对相关股票组合的影响
- **策略回测**：为事件驱动型投资策略提供历史事件影响量化数据
- **风险评估**：评估事件的持续影响和影响范围

## 3. 功能需求

### 3.1 输入接口

#### 3.1.1 输入参数定义

| 参数名 | 类型 | 必填 | 说明 | 示例 |
|--------|------|------|------|------|
| `stock_codes` | `List[str]` | 是 | 股票代码列表（含交易所后缀） | `["600000.SH", "000001.SZ"]` |
| `event_start_date` | `str` | 是 | 事件首次报道日期 | `"2024-12-01"` |
| `event_estimated_end_date` | `str` | 是 | 事件预估结束日期 | `"2025-01-15"` |
| `estimation_window` | `int` | 否 | 三因子模型估计窗口长度（交易日） | `252`（默认） |
| `initial_window_length` | `int` | 否 | 初始预测终点相对起点的长度L（交易日） | `30`（默认） |
| `stability_test_window` | `int` | 否 | 平稳性检验滑动窗口长度（交易日） | `30`（默认） |
| `factor_type` | `str` | 否 | 三因子类型：`"circulating"` 或 `"total"` | `"circulating"`（默认） |
| `sigma_min` | `float` | 否 | 最小噪音水平，用于核函数1的稳健性处理 | `0.005`（默认） |
| `sigma_min_cross` | `float` | 否 | 截面最小标准差，用于核函数3的稳健性处理 | `0.001`（默认） |
| `B_min` | `int` | 否 | 有效信号窗口最小样本数 | `5`（默认） |

**股票代码格式说明**：
- 上海证券交易所：`.SH` 后缀（如：`600000.SH`, `688256.SH`）
- 深圳证券交易所：`.SZ` 后缀（如：`000001.SZ`, `300274.SZ`）
- 必须与交易数据和 `events.json` 中的代码格式一致

**日期格式**：
- 标准ISO格式：`YYYY-MM-DD`
- 必须为交易日（程序应自动过滤非交易日）

#### 3.1.2 输入验证规则
1. 股票代码必须存在于股票列表中
2. 事件开始日期必须早于预估结束日期
3. 事件开始日期应在数据覆盖范围内（2015-11-02至2025-10-31）
4. 至少需要一只股票代码
5. 估计窗口长度应大于等于60个交易日

### 3.2 输出接口

#### 3.2.1 输出数据结构

系统输出一个包含以下字段的结构化数据（建议使用CSV或JSON格式）：

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `date` | `str` | 交易日期（YYYY-MM-DD） |
| `intensity` | `float` | 事件影响强度 I_E(t) |
| `breadth` | `int` | 事件影响广度 B_E(t) |
| `kernel_0` | `float` | 核函数 Y_E(t)⁽⁰⁾ = I_E(t) × B_E(t) |
| `kernel_1` | `float` | 核函数 Y_E(t)⁽¹⁾：标准化异常收益核（信号质量） |
| `kernel_2` | `float` | 核函数 Y_E(t)⁽²⁾：分位数偏度核（稳健不对称性） |
| `kernel_3` | `float` | 核函数 Y_E(t)⁽³⁾：峰度核（尾部风险） |
| `kernel_4` | `float` | 核函数 Y_E(t)⁽⁴⁾：离散度核（一致性） |
| `kernel_5` | `float` | 核函数 Y_E(t)⁽⁵⁾：持续性核（冲击惯性） |

**输出说明**：
- 日期序列：从事件开始日期到所有股票中最后一个事件窗口终点
- 强度序列：每日的平均绝对异常收益率（AR）
- 广度序列：每日仍处于事件窗口内的股票数量
- 缺失值处理：如果某日某股票无交易数据，该股票不参与当日计算

#### 3.2.2 输出示例

**CSV格式示例**：
```csv
date,intensity,breadth,total_impact,affected_stocks_count
2024-12-01,0.0234,5,0.1170,5
2024-12-02,0.0187,5,0.0935,5
2024-12-03,0.0156,5,0.0780,5
...
```

**JSON格式示例**：
```json
{
  "event_info": {
    "start_date": "2024-12-01",
    "stock_codes": ["600000.SH", "000001.SZ"],
    "total_stocks": 2,
    "impact_kernel_method": "entropy_exp"
  },
  "time_series": [
    {"date": "2024-12-01", "intensity": 0.0234, "breadth": 2, "total_impact": 0.0468},
    {"date": "2024-12-02", "intensity": 0.0187, "breadth": 2, "total_impact": 0.0374}
  ],
  "stock_windows": {
    "600000.SH": {"start": "2024-12-01", "end": "2024-12-20"},
    "000001.SZ": {"start": "2024-12-01", "end": "2024-12-25"}
  }
}
```

### 3.3 处理流程

#### 3.3.1 整体流程

```
输入 → 数据提取 → 三因子模型估计 → 异常收益率计算 → 
事件窗口确定 → 强度广度序列计算 → 总影响量计算（核函数） → 输出
```

#### 3.3.2 详细步骤

**步骤1：数据提取与预处理**
1. 读取股票交易数据（单个CSV文件：`all_stock_data_2015-2025_sorted.csv`）
2. 列名映射：`ts_code` → `code`，`trade_date` → `time`（日期格式：YYYYMMDD → datetime）
3. 读取三因子模型数据（选择对应的MarkettypeID）
4. 读取无风险利率数据
5. 数据对齐：确保所有数据的时间索引一致
6. 数据清洗：处理缺失值、异常值

**步骤2：收益率计算**
对每只股票 i，计算日收益率：
```
r_{i,t} = (close_{i,t} - close_{i,t-1}) / close_{i,t-1}
```

**步骤3：三因子模型估计**
对每只股票 i，使用估计窗口 [t₀ - estimation_window, t₀ - 1] 的数据，估计以下模型：
```
r_{i,t} - r_{f,t} = α_i + β_{i,M}(r_{M,t}-r_{f,t}) + β_{i,SMB}SMB_t + β_{i,HML}HML_t + ε_{i,t}
```

- 若 `factor_type="circulating"`：使用 RiskPremium1, SMB1, HML1
- 若 `factor_type="total"`：使用 RiskPremium2, SMB2, HML2
- 使用OLS回归估计参数 (α̂_i, β̂_{i,M}, β̂_{i,SMB}, β̂_{i,HML})

**步骤4：异常收益率计算**
在事件窗口期间，对每只股票计算异常收益率：
```
AR_{i,t} = (r_{i,t} - r_{f,t}) - [α̂_i + β̂_{i,M}(r_{M,t}-r_{f,t}) + β̂_{i,SMB}SMB_t + β̂_{i,HML}HML_t]
```

**步骤5：事件窗口终点确定（动态）**
对每只股票 i，执行以下算法：
1. 设初始预测终点 T₀ = t₀ + L（L为initial_window_length）
2. 从 T₀ 开始，对区间 [T₀, T₀+30] 的AR序列进行平稳性检验（如ADF检验）
2. 若通过平稳性检验：
   - 将终点往前一天，重复检验
   - 持续前移，直至不通过检验
   - 最终终点为最后一次通过检验的日期
3. 若第一次不通过：
   - 将终点往后顺延
   - 持续后移，直至首次通过检验
   - 最终终点为首次通过检验的日期
4. 确定该股票的事件窗口为 [t₀, t_{i,1}]

**步骤6：确定有效信号窗口**
- 设定全局参数 `B_min = 5`（最小可行样本数）
- 确定每个事件的有效信号终点 `T_effective`：满足 B_t ≥ B_min 的最后一个交易日 t
- 所有后续计算仅在 [t₀, T_effective] 窗口内进行

**步骤7：强度与广度序列计算**
在有效信号窗口内，对每个交易日 t ∈ [t₀, T_effective]，计算：
```
𝒜_E(t) = { i ∈ stock_codes | t ≤ t_{i,1} }  # 当日仍处于事件窗口的股票集合
I_E(t) = (1 / |𝒜_E(t)|) ∑_{i∈𝒜_E(t)} |AR_{i,t}|  # 平均绝对异常收益
B_E(t) = |𝒜_E(t)|  # 受影响股票数量
```

**步骤8：核函数计算**
在有效信号窗口内，计算所有6个核函数：

1. **Y_E(t)⁽⁰⁾** = I_E(t) × B_E(t)

2. **Y_E(t)⁽¹⁾** = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} Z_{i,t}
   - Z_{i,t} = |AR_{i,t}| / σ'(ε_i)
   - σ'(ε_i) = max(σ(ε_i), σ_min)，σ_min = 0.005

3. **Y_E(t)⁽²⁾** = (Σ_{i∈𝒜_E(t)} AR_{i,t}) × QS_E(t)
   - QS_E(t) = (Q3 + Q1 - 2×Q2) / (Q3 - Q1)，若Q3-Q1=0则QS_E(t)=0
   - 分层回退：B_t < 5 时设为 0

4. **Y_E(t)⁽³⁾** = Kurt_E(t)
   - Kurt_E(t) = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} [(AR_{i,t} - μ_t(AR)) / σ'_t(AR)]⁴
   - σ'_t(AR) = max(σ_t(AR), σ_min_cross)，σ_min_cross = 0.001
   - 分层回退：B_t < 10 时设为 0

5. **Y_E(t)⁽⁴⁾** = σ_t(AR) = sqrt((1 / (B_E(t)-1)) × Σ_{i∈𝒜_E(t)} (AR_{i,t} - μ_t(AR))²)

6. **Y_E(t)⁽⁵⁾** = Corr_i(AR_{i,t}, AR_{i,t-1})
   - 在重叠股票集 𝒜_overlap(t) = 𝒜_E(t) ∩ 𝒜_E(t-1) 上计算
   - 分层回退：|𝒜_overlap(t)| < 5 时设为 0

**步骤9：结果输出**
生成包含日期、强度、广度、所有核函数的时间序列，保存为指定格式。

## 4. 数据需求

### 4.1 数据源清单

#### 第一问所需数据

| 数据源 | 路径 | 格式 | 必需字段 |
|--------|------|------|----------|
| 股票交易数据 | `all_stock_data_2015-2025_sorted/all_stock_data_2015-2025_sorted.csv` | CSV | ts_code, trade_date, close |
| 三因子模型数据 | `指标模型和无风险利率/三因子模型指标/三因子模型指标(日)沪深A股/STK_MKT_THRFACDAY.csv` | CSV | TradingDate, RiskPremium1/2, SMB1/2, HML1/2 |
| 无风险利率 | `指标模型和无风险利率/无风险利率文件/TRD_Nrrate.csv` | CSV | Clsdt, Nrrdaydt |

**注意**：
- 股票交易数据为单个CSV文件，包含2015-11-02至2025-10-31的所有数据
- 原始列名 `ts_code`, `trade_date` 在加载时会自动映射为 `code`, `time`
- 股票代码格式使用后缀（`.SZ`, `.SH`），无需转换

#### 第二问额外所需数据

| 数据源 | 路径 | 格式 | 必需字段 |
|--------|------|------|----------|
| 日市场规模统计数据 | `日市场规模统计223317136(仅供南京财经大学使用)/TRD_MKStructD.csv` | CSV | SgnDate, DataSgnCode, AvgPE, TurnoverRate1 |
| 银行间同业拆借数据 | `银行间同业拆借数据日度数据224153156(仅供南京财经大学使用)/CMMPI_Uimd.csv` | CSV | Datesgn, Uimd01, Uimd07 |

**注意**：
- 日市场规模统计数据：默认使用统计口径编码"5"（如果不存在则使用第一个可用编码）
- 银行间同业拆借数据：默认使用期限类别"1d"
- 数据日期范围：2015-11-02至2025-10-31

### 4.2 数据质量要求

1. **完整性**：输入股票代码必须有完整的交易数据（在估计窗口和事件窗口期间）
2. **一致性**：所有数据源的日期格式必须一致（YYYY-MM-DD）
3. **覆盖性**：三因子数据和无风险利率数据必须覆盖所需的时间范围
4. **准确性**：数据值应在合理范围内（如收益率在±20%内）

### 4.3 数据预处理规则

1. **缺失值处理**：
   - 如果某只股票在估计窗口内有缺失交易日，使用前值填充或线性插值
   - 如果某只股票在事件窗口内有缺失交易日，该日不参与该股票的计算
   - 如果三因子或无风险利率缺失，使用前值填充

2. **异常值处理**：
   - 识别并标记异常收益率（如单日涨跌停±10%或异常波动）
   - 可选择剔除或保留（建议保留，因为可能是事件影响）

3. **交易日对齐**：
   - 所有数据必须按交易日对齐
   - 非交易日（周末、节假日）自动跳过

## 5. 数学模型

### 5.1 Fama-French三因子模型

**模型形式**：
```
r_{i,t} - r_{f,t} = α_i + β_{i,M} × RiskPremium_t + β_{i,SMB} × SMB_t + β_{i,HML} × HML_t + ε_{i,t}
```

**参数说明**：
- `r_{i,t}`：股票 i 在第 t 日的收益率
- `r_{f,t}`：第 t 日的无风险利率（日度化）
- `RiskPremium_t`：市场风险溢价因子（流通市值加权或总市值加权）
- `SMB_t`：市值因子（小盘股-大盘股）
- `HML_t`：账面市值比因子（高账面市值比-低账面市值比）
- `α_i`：个股特异收益
- `β_{i,M}, β_{i,SMB}, β_{i,HML}`：因子暴露系数
- `ε_{i,t}`：残差项（即异常收益AR_{i,t}）

### 5.2 异常收益率计算

```
AR_{i,t} = ε_{i,t} = (r_{i,t} - r_{f,t}) - [α̂_i + β̂_{i,M} × RiskPremium_t + β̂_{i,SMB} × SMB_t + β̂_{i,HML} × HML_t]
```

### 5.3 事件强度与广度

**强度（Intensity）**：
```
I_E(t) = (1 / |𝒜_E(t)|) × ∑_{i∈𝒜_E(t)} |AR_{i,t}|
```

**广度（Breadth）**：
```
B_E(t) = |𝒜_E(t)|
```

其中 `𝒜_E(t) = { i ∈ stock_codes | t ≤ t_{i,1} }` 为时刻 t 仍处于事件窗口内的股票集合。

### 5.4 事件窗口终点确定规则

1. **初始估计**：`T₀ = t₀ + L`
2. **平稳性检验**：对区间 `[T, T+stability_test_window]` 的AR序列进行ADF检验
3. **终点调整**：
   - 若通过检验 → 终点前移，重复检验，直至不通过
   - 若首次不通过 → 终点后移，重复检验，直至首次通过
4. **最终确定**：事件窗口为 `[t₀, t_{i,1}]`

### 5.5 有效信号窗口（Effective Signal Window）

由于 B_E(t) 随时间衰减，为保证所有核函数计算的有效性和稳健性，必须采用有效信号窗口：

1. **窗口确定**：
   - 设定全局参数 `B_min = 5`（最小可行样本数）
   - 确定每个事件的有效信号终点 `T_effective`：满足 B_t ≥ B_min 的最后一个交易日 t
   - 所有核函数的计算和后续的特征提取，都仅在 [t₀, T_effective] 窗口内进行

2. **分层回退计算逻辑（Tiered Fallback Logic）**：
   - Y_E(t)⁽²⁾：B_t ≥ 5 正常计算，B_t < 5 设为 0
   - Y_E(t)⁽³⁾：B_t ≥ 10 正常计算，B_t < 10 设为 0
   - Y_E(t)⁽⁵⁾：|𝒜_overlap(t)| ≥ 5 正常计算，|𝒜_overlap(t)| < 5 设为 0
   - Y_E(t)⁽⁰⁾、Y_E(t)⁽¹⁾、Y_E(t)⁽⁴⁾：整个有效信号窗口内可直接计算

### 5.6 事件冲击的核函数（Impact Kernels）

为从多维度刻画事件冲击的"指纹"，系统实现6个核函数：

#### 核函数0：基础核 Y_E(t)⁽⁰⁾
```
Y_E(t)⁽⁰⁾ = I_E(t) × B_E(t)
```
- **特点**：强度与广度的直接乘积，简单直观

#### 核函数1：标准化异常收益核 Y_E(t)⁽¹⁾
```
Z_{i,t} = |AR_{i,t}| / σ'(ε_i)
Y_E(t)⁽¹⁾ = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} Z_{i,t}
```
- **核心思想**：衡量异常收益相对于其正常波动水平的"意外程度"或统计显著性
- **稳健性处理**：σ'(ε_i) = max(σ(ε_i), σ_min)，σ_min = 0.005

#### 核函数2：分位数偏度核 Y_E(t)⁽²⁾
```
QS_E(t) = (Q3 + Q1 - 2×Q2) / (Q3 - Q1)
Y_E(t)⁽²⁾ = (Σ_{i∈𝒜_E(t)} AR_{i,t}) × QS_E(t)
```
- **核心思想**：使用对极端值不敏感的分位数来衡量冲击分布的偏斜方向
- **说明**：正值表示事件由"大赢家"驱动；负值表示由"大输家"驱动
- **分层回退**：B_t < 5 时设为 0

#### 核函数3：峰度核 Y_E(t)⁽³⁾
```
Kurt_E(t) = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} [(AR_{i,t} - μ_t(AR)) / σ'_t(AR)]⁴
Y_E(t)⁽³⁾ = Kurt_E(t)
```
- **核心思想**：衡量冲击分布的"肥尾性"，识别冲击是否由极少数极端离群点主导
- **稳健性处理**：σ'_t(AR) = max(σ_t(AR), σ_min_cross)，σ_min_cross = 0.001
- **分层回退**：B_t < 10 时设为 0

#### 核函数4：离散度核 Y_E(t)⁽⁴⁾
```
Y_E(t)⁽⁴⁾ = σ_t(AR) = sqrt((1 / (B_E(t)-1)) × Σ_{i∈𝒜_E(t)} (AR_{i,t} - μ_t(AR))²)
```
- **核心思想**：衡量受影响股票反应的"一致性"
- **说明**：值越低，表示板块同涨同跌的协同性越强；值越高，表示内部分化

#### 核函数5：持续性核 Y_E(t)⁽⁵⁾
```
Y_E(t)⁽⁵⁾ = Corr_i(AR_{i,t}, AR_{i,t-1})
```
- **核心思想**：衡量冲击模式在时间上的"惯性"或"动量"
- **计算范围**：在重叠股票集 𝒜_overlap(t) = 𝒜_E(t) ∩ 𝒜_E(t-1) 上计算
- **说明**：正值表示动量效应；负值表示反转效应；接近0表示模式日日新
- **分层回退**：|𝒜_overlap(t)| < 5 时设为 0

## 6. 技术规格

### 6.1 开发环境

- **Python版本**：≥ 3.13
- **包管理工具**：uv
- **依赖管理**：pyproject.toml

### 6.2 核心技术栈

| 技术/库 | 用途 | 版本要求 |
|---------|------|----------|
| pandas | 数据处理 | ≥2.0.0 |
| numpy | 数值计算 | ≥1.24.0 |
| scipy | 统计检验、分布拟合 | ≥1.11.0 |
| statsmodels | 统计检验、回归 | ≥0.14.0 |
| scikit-learn | 特征预处理、PCA、聚类 | ≥1.3.0 |
| matplotlib | 可视化 | ≥3.7.0 |
| arch | GARCH模型估计（第二问） | ≥6.0.0 |
| datetime | 日期处理 | 标准库 |

### 6.3 性能要求

- **处理速度**：单次计算（10只股票，252个交易日估计窗口）应在30秒内完成
- **内存占用**：不超过2GB（处理100只股票）
- **数据规模**：支持最多500只股票同时分析

### 6.4 可靠性要求

- **错误处理**：对输入参数进行严格验证，提供清晰的错误提示
- **异常恢复**：对数据缺失、计算异常等情况有容错机制
- **结果验证**：输出数据的合理性检查（如强度非负、广度非空等）

## 7. 接口规范

### 7.1 函数接口设计（建议）

```python
def calculate_event_intensity_breadth(
    stock_codes: List[str],
    event_start_date: str,
    event_estimated_end_date: str,
    estimation_window: int = 252,
    estimation_start_date: Optional[str] = None,
    estimation_end_date: Optional[str] = None,
    initial_window_length: int = 30,
    stability_test_window: int = 30,
    factor_type: str = "circulating",
    sigma_min: float = 0.005,
    sigma_min_cross: float = 0.001,
    B_min: int = 5,
    output_format: str = "csv"
) -> pd.DataFrame:
    """
    计算事件强度序列和广度序列
    
    Parameters
    ----------
    stock_codes : List[str]
        股票代码列表（含交易所后缀，格式：`600000.SH`, `000001.SZ`）
    event_start_date : str
        事件开始日期（YYYY-MM-DD）
    event_estimated_end_date : str
        事件预估结束日期（YYYY-MM-DD）
    estimation_window : int, default=252
        三因子模型估计窗口长度（交易日），当estimation_start_date和estimation_end_date为None时使用
    estimation_start_date : Optional[str], default=None
        估计窗口开始日期（YYYY-MM-DD），如果提供则使用固定日期范围
    estimation_end_date : Optional[str], default=None
        估计窗口结束日期（YYYY-MM-DD），如果提供则使用固定日期范围
    initial_window_length : int, default=30
        初始预测终点相对起点的长度L（交易日）
    stability_test_window : int, default=30
        平稳性检验滑动窗口长度（交易日）
    factor_type : str, default="circulating"
        三因子类型："circulating"（流通市值加权）或 "total"（总市值加权）
    sigma_min : float, default=0.005
        最小噪音水平，用于核函数1的稳健性处理
    sigma_min_cross : float, default=0.001
        截面最小标准差，用于核函数3的稳健性处理
    B_min : int, default=5
        有效信号窗口最小样本数
    output_format : str, default="csv"
        输出格式："csv" 或 "json"
    
    Returns
    -------
    pd.DataFrame
        包含 date, intensity, breadth, kernel_0 到 kernel_5 列的DataFrame
    
    Note
    ----
    - 如果同时提供了estimation_start_date和estimation_end_date，则使用固定日期范围作为估计窗口
    - 否则使用相对交易日数量（estimation_window）作为估计窗口
    - 固定日期范围模式适用于实测功能，确保所有股票使用相同的估计窗口日期范围
    """
    pass
```

### 7.2 命令行接口（可选）

```bash
uv run python -m baycup.analyze \
    --stock-codes "600000.SH,000001.SZ" \
    --start-date "2024-12-01" \
    --end-date "2025-01-15" \
    --output output/event_analysis.csv
```

## 8. 测试需求

### 8.1 单元测试

1. **数据加载测试**：验证数据文件读取正确性
2. **收益率计算测试**：验证收益率计算公式正确性
3. **三因子模型估计测试**：验证OLS回归结果合理性
4. **异常收益率计算测试**：验证AR计算正确性
5. **平稳性检验测试**：验证窗口终点确定逻辑
6. **强度广度计算测试**：验证序列计算正确性

### 8.2 集成测试

1. **端到端测试**：使用真实案例数据（如题目中提到的永吉股份、华润三九等）进行完整流程测试
2. **边界条件测试**：
   - 单只股票的情况
   - 事件窗口极短（<10天）或极长（>100天）
   - 股票数据不完整的情况

### 8.3 验证标准

1. **数值合理性**：
   - 强度序列应为非负值
   - 广度序列应为非递减（或先增后减）
   - 强度值应在合理范围内（如 < 0.5）
2. **时间连续性**：日期序列应为连续交易日，无缺失
3. **数据一致性**：输出数据与中间计算结果一致

## 9. 文档要求

### 9.1 代码文档

- 函数和类必须有详细的docstring
- 复杂算法应有注释说明
- 参数和返回值类型应明确标注

### 9.2 用户文档

- 使用说明文档（README或用户手册）
- 示例代码和使用案例
- 常见问题解答（FAQ）

## 10. 扩展性考虑

### 10.1 已实现功能

1. **核函数系统**：实现6个核函数从多维度刻画事件冲击
2. **批量处理**：支持多个事件同时分析
3. **可视化**：生成强度-广度时间序列图表
4. **特征提取**：提取五类特征（全局、平均、峰值、波动、高级稳定性）
5. **聚类分析**：支持PCA降维和K-Means聚类
6. **第二轮分析**：基于已有核函数结果进行特征提取、聚类和分布拟合
7. **概率分布拟合**：对聚类结果进行事件发生和持续时间分布拟合
8. **分布拟合可视化**：为每个聚类类别自动生成分布拟合可视化图表，包含直方图、KDE曲线和拟合分布曲线，并显示数学公式和拟合参数
9. **聚类评估工具**：独立的聚类评估工具，支持轮廓系数计算、肘部法则可视化和PCA载荷矩阵分析
10. **三维PCA可视化**：支持PC1、PC2、PC3三维散点图展示，自动降级为二维（如主成分不足3个）
11. **输出目录备份**：第二轮分析自动备份并清空输出目录，避免覆盖重要结果

### 10.2 可扩展点

未来可能的扩展方向请参考 `todo-specs.md`，包括但不限于：
- 支持更多因子模型（如五因子模型）
- 支持不同市场的因子数据
- 支持自定义事件窗口确定规则

## 11. 风险与限制

### 11.1 已知限制

1. **数据依赖性**：系统完全依赖提供的数据文件，数据质量直接影响结果
2. **模型假设**：基于Fama-French三因子模型，假设市场有效性
3. **窗口确定**：平稳性检验方法的选择可能影响事件窗口终点的确定

### 11.2 风险点

1. **数据缺失**：某些股票可能缺少必要的历史数据
2. **计算复杂度**：大量股票时计算时间可能较长
3. **参数敏感性**：估计窗口长度等参数的选择可能影响结果

### 11.3 缓解措施

1. 提供数据完整性检查功能
2. 优化算法，支持并行计算
3. 提供参数敏感性分析工具

## 12. 第二轮分析：特征提取、聚类与分布拟合

### 12.1 功能概述

第二轮分析基于第一轮分析生成的核函数结果（CSV文件），进行以下操作：
1. 批量特征提取（包含20个特征）
2. 特征预处理和标准化
3. PCA降维（可选）
4. K-Means聚类（默认使用指定K值，默认K=4）
5. 概率分布拟合（事件发生分布和持续时间分布）

### 12.2 特征提取详细说明

系统提取20个特征，分为五类：

#### 第一类：全局与规模特征（3个）
- `L_i`: 时间窗口长度（交易日数）
- `B_E_1`: 初始广度（事件第一天的受影响股票数）
- `cumulative_kernel_0`: 累积总冲击 ∑ Y_E(t)⁽⁰⁾

#### 第二类：平均性质特征（6个）
- `mean_intensity`: 平均强度 mean(I_E(t))
- `mean_kernel_1`: 平均信号质量 mean(Y_E(t)⁽¹⁾)
- `mean_kernel_2`: 平均不对称性 mean(Y_E(t)⁽²⁾)
- `mean_kernel_3`: 平均尾部风险 mean(Y_E(t)⁽³⁾)
- `mean_kernel_4`: 平均离散度 mean(Y_E(t)⁽⁴⁾)
- `mean_kernel_5`: 平均持续性 mean(Y_E(t)⁽⁵⁾)

#### 第三类：峰值特征（5个）
- `max_intensity`: 峰值强度 max(I_E(t))
- `max_intensity_time_ratio`: 峰值强度出现时间 t/L_i
- `max_kernel_1`: 峰值信号质量 max(Y_E(t)⁽¹⁾)
- `max_kernel_1_time_ratio`: 峰值信号质量出现时间 t/L_i
- `half_life_ratio`: 半衰期 t_half / L_i（强度衰减到峰值50%所需时间）

#### 第四类：波动特征（2个）
- `std_intensity`: 强度波动率 std(I_E(t))
- `kernel_4_time_correlation`: 离散度演化趋势 corr(Y_E(t)⁽⁴⁾, time_index)

#### 第五类：高级稳定性特征（4个）
- `intensity_quality_deviation`: 强度-质量偏离度
  - 数学定义：F_01_MSE = mean[(Y^(0)(t) - Y^(1)(t))²]
  - 衡量原始总冲击与信号质量调整后的冲击之间的偏离程度
  
- `asymmetry_stability`: 不对称性稳定性
  - 数学定义：F_2_PctVar = mean[Δ^(2)(t)²]，其中 Δ^(2)(t) = [Y^(2)(t) - Y^(2)(t-1)] / max(|Y^(2)(t-1)|, ε)
  - 衡量不对称性的稳定性
  
- `persistence_stability`: 持续性稳定性
  - 数学定义：F_5_PctVar = mean[Δ^(5)(t)²]，其中 Δ^(5)(t) = [Y^(5)(t) - Y^(5)(t-1)] / max(|Y^(5)(t-1)|, ε)
  - 衡量冲击模式惯性的稳定性
  
- `rise_fall_asymmetry`: 冲击形态非对称性
  - 数学定义：Asym = (t_fall - t_rise) / (t_rise + t_fall)
  - 衡量事件冲击的上升和回落速度差异

**注意**：`market_synchronicity`（市场同步性）特征已从特征提取中移除，原因是在大多数情况下数据不可用（需要 `market_excess_return` 列），导致该特征在所有事件中均为常数（0.0），不提供有用信息。

### 12.3 聚类分析流程

1. **特征预处理**：
   - 缺失值填充：使用中位数填充
   - 标准化：使用StandardScaler（Z-score标准化）

2. **PCA降维**（可选）：
   - 默认保留解释95%方差的主成分
   - 可自定义方差阈值

3. **确定最优K值**（可选）：
   - 默认使用指定的K值（默认K=4）
   - 如需自动确定，可在聚类评估时使用轮廓系数分析
   - 轮廓系数分析范围：K=2到K=10（可自定义）
   - 选择轮廓系数最大的K值

4. **K-Means聚类**：
   - 使用sklearn的KMeans算法
   - 固定随机种子以保证可重复性

### 12.4 概率分布拟合

#### 12.4.1 事件发生概率分布

对每个聚类类别，拟合事件发生的时间间隔分布：
- **分布类型**：泊松分布（通过指数分布近似）
- **参数估计**：λ（年化发生率）
- **拟合优度**：Kolmogorov-Smirnov检验

#### 12.4.2 事件持续概率分布

对每个聚类类别，自动选择最优的持续时间分布：
- **候选分布**：
  - 指数分布（Exponential）：无记忆性
  - 韦伯分布（Weibull）：包含形状参数，更灵活
  - 对数正态分布（Lognormal）：对比选项
- **模型选择**：使用AIC（Akaike Information Criterion）选择最优模型
- **拟合优度**：Kolmogorov-Smirnov检验

### 12.5 输出目录管理

第二轮分析在执行前会自动处理输出目录：
- **备份旧内容**：如果输出目录存在且有内容，会自动创建带时间戳的ZIP备份文件（格式：`backup_YYYYMMDD_HHMMSS.zip`）
- **清空目录**：备份完成后清空输出目录，准备存储新的分析结果
- **备份位置**：备份文件保存在输出目录的父目录中
- **错误处理**：如果备份或清空失败，会给出警告并继续使用现有目录

### 12.6 接口规范

#### 12.6.1 命令行接口

```bash
uv run python -m baycup.second_round_analyzer \
    --events-dir output/events \
    --output-dir output/second_round \
    [--min-event-id MIN] \
    [--max-event-id MAX] \
    [--pca-variance-threshold 0.95] \
    [--n-clusters K] \
    [--no-pca] \
    [--no-compute-metrics] \
    [--k-min 2] \
    [--k-max 10] \
    [--skip-pca-loadings]
```

#### 12.6.2 Python API

```python
from baycup.second_round_analyzer import SecondRoundAnalyzer

analyzer = SecondRoundAnalyzer()

# 加载事件数据
events_dict = analyzer.load_events_from_csv(
    events_dir="output/events",
    min_event_id=None,
    max_event_id=None,
)

# 提取特征
features_df = analyzer.extract_features_for_all_events(events_dict)

# 执行聚类
clustering_df, labels, clusterer, features_preprocessed = analyzer.perform_clustering(
    features_df=features_df,
    use_pca=True,
    variance_threshold=0.95,
    n_clusters=None,  # 自动确定
)

# 保存结果
analyzer.save_results(
    output_dir="output/second_round",
    features_df=features_df,
    clustering_df=clustering_df,
    clusterer=clusterer,
    labels=labels,
    features_preprocessed=features_preprocessed,
)

# 执行分布拟合
analyzer.fit_and_save_distributions(
    output_dir="output/second_round",
    clustering_df=clustering_df,
    events_dict=events_dict,
)
```

### 12.7 输出文件说明

1. **features.csv**：特征矩阵（每行一个事件，每列一个特征）
2. **clustering_results.csv**：带聚类标签的特征矩阵
3. **pca_visualization.png**：PCA降维后的三维可视化图（PC1, PC2, PC3）
4. **clustering_stats.txt**：聚类统计信息
   - 总事件数、聚类数量
   - 各聚类样本数
   - PCA信息
   - 特征统计
5. **distribution_fits.json**：分布拟合结果
   - 每个聚类的分布类型和参数
   - 拟合优度指标（KS统计量、p值、AIC等）
6. **distribution_occurrence_cluster_{cluster_id}.png**：事件发生概率分布可视化图表（每个聚类一张）
7. **distribution_duration_cluster_{cluster_id}.png**：事件持续时间概率分布可视化图表（每个聚类一张）

### 12.8 技术实现细节

#### 12.8.1 数据加载
- 从CSV文件读取核函数结果
- 支持事件ID范围过滤
- 自动解析文件名中的事件ID

#### 12.8.2 特征提取
- 批量处理所有事件
- 处理缺失值和异常值
- 保证特征计算的数值稳定性

#### 12.8.3 聚类分析
- 使用轮廓系数自动确定最优K值（默认K=4）
- 支持PCA降维以减少维度（默认保留95%方差）
- 保存聚类器和预处理器的状态
- 支持三维PCA可视化（PC1, PC2, PC3）
- 提供独立的聚类评估工具（轮廓系数、肘部法则、PCA载荷矩阵）

#### 12.8.4 分布拟合
- 使用scipy.stats进行分布参数估计
- 自动选择最优分布模型（基于AIC）
- JSON序列化时处理numpy类型转换

#### 12.8.5 分布拟合可视化
- **事件发生概率分布可视化**：为每个聚类类别绘制事件间隔时间的分布图
  - 包含观测数据直方图、KDE曲线和指数分布拟合曲线
  - 在图表左上角显示指数分布的PDF数学公式（使用ASCII字符避免乱码）
  - 在图表右侧显示拟合参数（lambda、scale、KS统计量、KS p值）
- **事件持续时间概率分布可视化**：为每个聚类类别绘制影响窗口长度的分布图
  - 包含观测数据直方图、KDE曲线和多个候选分布拟合曲线（韦伯分布、对数正态分布、指数分布）
  - 突出显示最佳拟合分布（通过AIC选择）
  - 在图表左上角显示最佳分布的PDF数学公式
  - 在图表右侧显示拟合参数（分布类型、参数值、AIC、KS统计量、KS p值）
- **字体设置**：强制使用SimHei字体，确保中文正确显示
- **布局优化**：图例位于右上角，参数信息框位于正右方（垂直居中），避免重叠
- **自动生成**：在分布拟合完成后自动为所有聚类类别生成可视化图表
- **文件命名**：`distribution_occurrence_cluster_{cluster_id}.png` 和 `distribution_duration_cluster_{cluster_id}.png`

### 12.9 聚类评估工具

系统提供了独立的聚类评估工具 `baycup.clustering_analysis`，用于计算和可视化聚类评估指标：

#### 12.9.1 功能特性

1. **轮廓系数和Inertia计算**：
   - 计算不同K值下的轮廓系数和簇内平方误差和（Inertia）
   - 自动确定最优K值（基于轮廓系数）
   - 保存结果为JSON和文本格式

2. **肘部法则可视化**：
   - 绘制Inertia随K值变化的曲线图
   - 帮助识别最优聚类数量
   - 输出PNG格式（已移除PDF格式，避免重复）

3. **PCA载荷矩阵分析**：
   - 计算主成分与原始特征的载荷矩阵
   - 生成热力图可视化载荷关系
   - 识别每个主成分的主要贡献特征

#### 12.9.2 命令行接口

```bash
# 计算轮廓系数和Inertia
uv run python -m baycup.clustering_analysis silhouette \
    --features-file output/second_round/features.csv \
    --output-dir output/second_round

# 绘制肘部法则图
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

#### 12.9.3 输出文件

- **clustering_metrics.json**：包含轮廓系数和Inertia的完整数据
- **silhouette_scores.json**：向后兼容的轮廓系数文件
- **silhouette_scores.txt**：文本格式的轮廓系数结果
- **elbow_method.png**：肘部法则图
- **elbow_method_data.json**：Inertia数据及下降率
- **pca_loadings_matrix.csv**：载荷矩阵数据
- **pca_loadings_heatmap.png**：载荷矩阵热力图
- **pca_loadings_stats.json**：PCA载荷矩阵统计信息

#### 12.9.4 集成到第二轮分析

第二轮分析工具默认自动计算聚类评估指标（轮廓系数、肘部法则图、PCA载荷矩阵）。如需跳过，可使用 `--no-compute-metrics` 和 `--skip-pca-loadings` 参数：

```bash
# 默认行为：自动计算所有评估指标
uv run python -m baycup.second_round_analyzer \
    --events-dir output/events \
    --output-dir output/second_round

# 跳过评估指标计算
uv run python -m baycup.second_round_analyzer \
    --events-dir output/events \
    --output-dir output/second_round \
    --no-compute-metrics \
    --skip-pca-loadings
```

### 12.10 三维PCA可视化

系统支持三维PCA可视化，展示数据在PC1、PC2、PC3三个维度上的分布：

- **可视化方式**：使用matplotlib的3D散点图
- **颜色映射**：使用viridis颜色映射显示聚类标签
- **交互性**：在交互环境中可旋转查看
- **自动降级**：如果主成分不足3个，自动使用二维可视化

## 13. 第二问：波动率预测模型

### 13.1 功能概述

第二问实现了基于GJR-GARCH模型的波动率预测系统，用于分析不同事件类别对投资组合波动率的动态影响。系统支持基准模型（GJR-GARCH-JD）和多因子扩展模型（GJR-GARCH-X），并能够按事件类别分别建模。

### 13.2 数据源扩展

#### 13.2.1 日市场规模统计数据

系统在 `DataLoader` 中实现了日市场规模统计数据的加载功能：

- **数据文件**：`日市场规模统计223317136(仅供南京财经大学使用)/TRD_MKStructD.csv`
- **字段处理**：
  - `SgnDate` → `TradingDate`（日期格式转换）
  - `DataSgnCode`：统计口径编码（支持按编码筛选，默认使用"5"）
  - `AvgPE`：平均市盈率（转换为数值型）
  - `TurnoverRate1`：换手率(总股本)（转换为数值型）
- **功能特性**：
  - 支持按统计口径编码筛选（默认"5"，如果不存在则使用第一个可用编码）
  - 支持日期范围筛选
  - 自动处理数据类型转换和缺失值

#### 13.2.2 银行间同业拆借数据

系统实现了银行间同业拆借数据的加载和利率转换：

- **数据文件**：`银行间同业拆借数据日度数据224153156(仅供南京财经大学使用)/CMMPI_Uimd.csv`
- **字段处理**：
  - `Datesgn` → `TradingDate`（日期格式转换）
  - `Uimd01`：期限类别（支持按期限筛选，默认"1d"）
  - `Uimd07`：加权平均利率(%)（年化利率，转换为数值型）
- **功能特性**：
  - 支持按期限类别筛选（默认"1d"）
  - 连续复利转换：将年化利率转换为日度利率
    $$DailyRate = \frac{\ln(1 + \frac{Uimd07}{100})}{365}$$
  - 市场恐慌情绪指标计算：`PanicEmotion = DailyRate - RiskFreeRate`
  - 支持日期范围筛选

#### 13.2.3 股票数据优化

- 实现了分块读取（chunksize=100000）以优化大文件加载性能
- 支持按日期和股票代码在分块内筛选，减少内存占用
- 添加了加载进度提示

### 13.3 投资组合构建

#### 13.3.1 等权重投资组合

系统实现了 `PortfolioBuilder` 类，用于构建等权重投资组合：

- **数学公式**：
  $$R_{p,t} = \frac{1}{N_t} \sum_{i=1}^{N_t} R_{i,t}$$
  其中 $N_t$ 是时刻 $t$ 有交易数据的股票数量
- **功能特性**：
  - 对每个事件，在事件窗口期内构建等权重投资组合
  - 自动处理缺失值：如果某日某股票无数据，该股票不参与当日计算
  - 返回投资组合日收益率时间序列
  - 支持日期范围筛选

### 13.4 面板数据构建

#### 13.4.1 PanelDataBuilder类

系统实现了 `PanelDataBuilder` 类，用于构建面板数据：

- **核心功能**：
  - 加载聚类结果（从第二轮分析结果）
  - 加载事件特征（从第一问的核函数结果）
  - 加载事件定义（从events.json）
  - 按事件类别分组构建面板数据

#### 13.4.2 事件数据聚合

- **流程**：先聚合单事件数据，再按类别纵向拼接
- **单事件数据包含**：
  - 投资组合收益率序列
  - 事件特征序列（强度、核函数值）
  - 市场环境指标（市盈率、换手率、恐慌情绪）
  - 事件ID和原始日期信息
- **拼接规则**：
  - 按聚类类别分组
  - 同一类别下所有事件的数据块纵向拼接
  - 生成连续索引（从0开始）供GARCH模型使用
  - 保留Event_ID列用于追溯

#### 13.4.3 JumpDummy变量生成

- **定义规则**：
  - 当时间点 `t` 是某一个新事件数据块的第一天时，`JumpDummy_t = 1`
  - 在所有其他情况下，`JumpDummy_t = 0`
  - 整个面板数据的第一行，`JumpDummy` 值为0
- **实现方式**：基于 `Event_ID` 列的变化自动识别事件边界

#### 13.4.4 事件特征整合

- **数据来源**：从第一问的输出结果（CSV文件）中读取
- **支持的特征**：
  - 事件强度序列（`intensity`）
  - 核函数序列（`kernel_0` 到 `kernel_5`）
- **整合方式**：按事件ID和日期对齐，映射到面板数据的对应行

#### 13.4.5 市场环境指标整合

- **整合的指标**：
  - 平均市盈率（`AvgPE`）
  - 换手率（`TurnoverRate1`）
  - 市场恐慌情绪（`PanicEmotion`）
- **对齐方式**：按 `TradingDate` 对齐所有市场指标
- **缺失值处理**：使用前向填充（ffill）

#### 13.4.6 面板数据优化功能（第十节支持）

系统在 `PanelDataBuilder` 类中实现了以下优化所需的数据准备功能：

**全局特征加载**：
- `load_global_features()`: 从特征矩阵CSV或事件序列数据加载全局特征（B_E_1、L_i等）

**事件边界处理**：
- `add_lag_variables()`: 为每个事件单独生成滞后变量（事件边界处为0）
  - 用于事件簇1和2的优化中，为交互项和PCA主成分生成滞后一期变量
  - 确保因子相对于收益率序列滞后一期
- `add_moving_average()`: 为每个事件单独计算移动平均（不跨事件边界）
- `add_time_decay()`: 计算时间衰减变量 time_decay = 1 / (t - t₀ + 1)

**交互项构造**：
- `add_interaction_terms()`: 根据事件簇类别生成不同的交互项
  - 簇1：Interaction_1 = Event_Intensity × PanicEmotion，Interaction_2 = Event_Intensity × TurnoverRate
  - 簇2：Interaction_3 = Event_Intensity × AvgPE，Interaction_4 = B_E_1 × time_decay

**核函数PCA分析**：
- `apply_kernel_pca()`: 对核函数序列进行PCA分析（排除Kernel_3）
  - 处理缺失值（删除NaN行）
  - 按列标准化（跨越所有事件）
  - 对整个簇进行一次PCA
  - 返回主成分和PCA对象（包含载荷矩阵）

### 13.5 GJR-GARCH模型实现

#### 13.5.1 GJRGARCHModel类

系统实现了 `GJRGARCHModel` 类，封装了GJR-GARCH模型的估计功能：

- **模型结构**：
  - **均值方程**：AR(1)
    $$R_t = c + \phi_1 R_{t-1} + \epsilon_t$$
  - **方差方程**：GJR-GARCH(1,1)
    $$\sigma_t^2 = \omega + (\alpha + \gamma I_{t-1})\epsilon_{t-1}^2 + \beta\sigma_{t-1}^2$$
    其中 $I_{t-1} = 1$ 当 $\epsilon_{t-1} < 0$，否则为0（杠杆效应）
  - **残差分布**：学生t分布 $z_t \sim St(0, 1, \nu)$
- **技术实现**：使用 `arch` 库（版本≥6.0.0）

#### 13.5.2 基准模型：GJR-GARCH-JD

- **方差方程扩展**：
  $$\sigma_t^2 = \omega + (\alpha + \gamma I_{t-1})\epsilon_{t-1}^2 + \beta\sigma_{t-1}^2 + \delta_{JD} \cdot \text{JumpDummy}_t$$
- **功能特性**：
  - 支持在方差方程中引入JumpDummy变量
  - 自动数据缩放：当收益率标准差<0.01时，自动缩放100倍以改善优化器收敛
  - 收敛失败时自动重试（尝试不同缩放策略）
  - 返回模型结果对象，包含AIC、BIC等拟合优度指标

#### 13.5.3 多因子扩展模型：GJR-GARCH-X

- **方差方程扩展**：
  $$\sigma_t^2 = \omega + (\alpha + \gamma I_{t-1})\epsilon_{t-1}^2 + \beta\sigma_{t-1}^2 + \delta_{JD} \cdot \text{JumpDummy}_t + \sum_{j} \delta_j X_{j,t}$$
- **X因子来源**：
  - **事件特征类**：
    - `event_intensity`：事件强度序列
    - `event_kernels`：所有核函数（kernel_0到kernel_5）
  - **市场环境类**：
    - `market_indicators`：平均市盈率、换手率、市场恐慌情绪
  - **组合类**：
    - `event_and_market`：事件特征+市场环境
    - `core_features`：核心特征（强度+核心核函数）
- **功能特性**：
  - 支持在均值方程中引入外生变量（ARX模型）
  - 自动对齐收益率序列和外生变量
  - 数据缩放和收敛处理同基准模型
  - 支持模型选择（基于AIC/BIC）

#### 13.5.4 模型选择

系统实现了模型比较和选择逻辑，用于从多个候选模型中选择最优模型：

- **比较候选模型**：
  1. 基准模型（GJR-GARCH-JD）
  2. 扩展模型（各种X因子组合）
- **选择准则**：基于AIC或BIC（可指定，默认使用AIC）
- **AIC/BIC提取**：
  - 安全地提取模型结果的AIC和BIC属性
  - 支持多种提取方式（hasattr检查、getattr回退）
  - 如果提取失败，给出警告但继续处理
- **模型过滤逻辑**：
  - 只考虑成功拟合且AIC/BIC有效的模型
  - 过滤掉AIC/BIC为None或NaN的模型
  - 使用小写键名（'aic', 'bic'）进行字典访问，确保兼容性
- **错误处理**：
  - 如果所有模型都失败，使用基准模型作为默认选择（即使AIC/BIC不可用）
  - 如果基准模型也失败，抛出清晰的错误信息
  - 捕获模型拟合过程中的异常，继续处理其他模型
- **返回结果**：
  - 返回最优模型的信息（模型结果、参数、AIC/BIC、模型名称等）
  - 同时保存基准模型和所有扩展模型的结果，便于后续分析

### 13.6 波动率分析流程

#### 13.6.1 VolatilityAnalyzer类

系统实现了 `VolatilityAnalyzer` 类，作为波动率分析的主入口：

- **核心功能**：
  - 集成数据加载、面板数据构建和模型估计
  - 按事件类别分别建模
  - 自动选择最优模型
  - **第十节优化策略**：针对不同事件簇应用差异化优化策略
  - 保存结果和模型摘要（包括优化结果和PCA载荷矩阵）

#### 13.6.2 分析流程

1. **数据准备**：
   - 加载聚类结果
   - 加载事件特征
   - 加载事件定义
   - 加载全局特征（用于优化策略）
2. **面板数据构建**（支持缓存）：
   - 检查输出目录是否已有面板数据文件
   - 如果存在，从缓存加载（避免重复构建）
   - 如果不存在，构建新的面板数据
   - 对每个聚类类别，构建面板数据
   - 包含投资组合收益率、事件特征、市场指标、JumpDummy
3. **模型估计**：
   - 估计基准模型（GJR-GARCH-JD）
   - 估计多个扩展模型（GJR-GARCH-X）
   - 基于AIC/BIC选择最优模型
4. **优化策略应用**（第十节）：
   - 根据事件簇类别（0、1、2）应用相应的优化策略
   - 簇0：时滞效应、移动平均、核函数信号质量
   - 簇1和2：交互项构造、核函数PCA分析
   - 评估所有优化尝试的模型拟合优度
5. **结果保存**：
   - 保存面板数据（CSV格式）
   - 保存模型结果（JSON格式，包含优化结果）
   - 保存PCA载荷矩阵（CSV格式，如果进行了PCA）
   - 保存模型摘要（CSV和文本格式，包含优化摘要）

#### 13.6.3 输出文件

- **面板数据**：`panel_data_cluster_{cluster_id}.csv`
- **模型结果**：`model_results_cluster_{cluster_id}.json`（包含优化结果）
- **PCA载荷矩阵**：`pca_loadings_cluster_{cluster_id}.csv`（如果进行了PCA）
- **模型汇总**：`model_summary.csv`、`model_summary.txt`（包含优化摘要）

### 13.7 第十节：波动模型优化（已实现）

#### 13.7.1 VolatilityOptimizer类

系统实现了 `VolatilityOptimizer` 类，专门处理第十节的波动模型优化策略：

- **核心功能**：
  - 针对不同事件簇实现差异化的优化策略
  - 评估所有优化尝试的模型拟合优度（AIC/BIC）
  - 与基准模型比较，选择最优优化策略

#### 13.7.2 事件簇0的优化（共识型行业事件）

实现三个优化尝试：

**尝试一：引入时滞效应**
- 添加Event_Intensity的滞后1期变量
- 每个事件的第一天滞后变量为0
- 不跨事件边界

**尝试二：使用移动平均平滑噪音**
- 生成Event_Intensity_MA3（3日移动平均）
- 每个事件单独计算，不跨事件边界
- 边界处理：第1天=原值，第2天=前2天平均，第3天及以后=3日平均

**尝试三：检验核心核函数的信号质量**
- 使用Kernel_1代替Event_Intensity
- Kernel_1代表"信号质量调整后的冲击"

#### 13.7.3 事件簇1和2的优化（舆情与主题炒作事件、宏观或结构性变革事件）

实现两个优化尝试：

**重要说明**：
- 以下所有因子都需要相对于收益率序列滞后一期
- 以下所有因子加入时都需要乘以本事件昨日的市场冲击 ε_{t-1}^2
- 注意：不跨事件加市场冲击！如果是事件的第一天，请乘以0

**市场冲击计算**：
- 实现`_compute_market_shock()`方法，计算市场冲击序列 ε_{t-1}^2
- 市场冲击 = returns²（收益率的平方）
- 对于每个事件单独处理，不跨事件边界
- 事件第一天市场冲击为0（因为没有"昨日"）
- 事件第二天及以后：市场冲击为昨日收益率的平方

**尝试一：构造交互项**
- **簇1**：
  - Interaction_1 = Event_Intensity × PanicEmotion（"火上浇油"效应）
  - Interaction_2 = Event_Intensity × TurnoverRate（高换手驱动高波动）
  - 尝试三种组合：单独项A、单独项B、两者同时
  - **处理流程**：
    1. 所有交互项因子需滞后一期，使用`add_lag_variables()`方法生成滞后变量
    2. 将滞后后的因子乘以本事件昨日的市场冲击 ε_{t-1}^2
- **簇2**：
  - Interaction_3 = Event_Intensity × AvgPE（估值调整）
  - Interaction_4 = B_E_1 × time_decay（影响越广，余波越长）
  - 尝试三种组合：单独项A、单独项B、两者同时
  - **处理流程**：
    1. 所有交互项因子需滞后一期，使用`add_lag_variables()`方法生成滞后变量
    2. 将滞后后的因子乘以本事件昨日的市场冲击 ε_{t-1}^2

**尝试二：核函数PCA分析**
- 排除Kernel_3（避免"假零"污染）
- 提取核函数列（Kernel_0, Kernel_1, Kernel_2, Kernel_4, Kernel_5）
- 按列标准化（跨越所有事件）
- 对整个簇进行一次PCA
- 分析解释方差比，决定保留主成分数量（默认3个）
- 在主成分矩阵中，NaN行保持为NaN
- 保存PCA载荷矩阵用于结果解释
- **处理流程**：
  1. PCA主成分因子需相对于收益率序列滞后一期，使用`add_lag_variables()`方法为每个主成分生成滞后变量
  2. 将滞后后的PCA主成分乘以本事件昨日的市场冲击 ε_{t-1}^2

#### 13.7.4 优化结果评估

- **评估指标**：AIC/BIC改进幅度（与基准模型比较）
- **选择逻辑**：选择AIC改进最大的优化尝试
- **结果保存**：
  - 所有尝试的结果（模型、AIC/BIC、改进幅度）
  - 最优尝试信息
  - PCA载荷矩阵（如果进行了PCA）
  - 优化摘要（文本格式）

### 13.8 技术特性

#### 13.8.1 数据缩放和收敛优化

- **自动缩放**：当收益率标准差<0.01时，自动缩放100倍
- **收敛处理**：
  - 如果手动缩放失败，自动重试（不缩放或使用arch库内部缩放）
  - 捕获收敛警告，但不中断程序
  - 只考虑成功拟合的模型进行选择

#### 13.8.2 错误处理

- **数据加载错误**：提供详细的错误信息和回退机制
  - 统计口径编码不存在时，自动使用第一个可用编码并给出警告
  - 数据类型转换失败时，提供清晰的错误提示
- **模型拟合错误**：
  - 捕获异常，继续处理其他模型
  - 区分模型拟合失败和AIC/BIC提取失败
  - 即使基准模型失败，也能从扩展模型中选择最优模型
- **模型选择错误**：
  - 如果所有模型的AIC/BIC都不可用，使用基准模型作为默认选择
  - 确保best_model_name变量在所有代码路径中都有定义
  - 提供清晰的错误信息，说明模型选择失败的原因
- **缺失值处理**：
  - 自动前向填充或跳过
  - PCA分析时删除NaN行，只对有效数据进行分析

#### 13.8.3 性能优化

- **分块读取**：大文件使用分块读取，减少内存占用
- **数据过滤**：在读取过程中过滤，减少不必要的数据处理
- **缓存机制**：面板数据构建支持缓存，避免重复构建
  - 检查输出目录中是否已有面板数据文件
  - 如果存在，从缓存加载而不是重新构建
  - 如果加载失败或文件不存在，则重新构建

#### 13.8.4 市场冲击计算

- **实现方法**：`VolatilityOptimizer._compute_market_shock()`
- **计算逻辑**：
  - 市场冲击 ε_{t-1}^2 = returns²（收益率的平方）
  - 按事件分组处理，不跨事件边界
  - 事件第一天市场冲击为0（因为没有"昨日"）
  - 事件第二天及以后：市场冲击为昨日收益率的平方
- **应用场景**：事件簇1和2的优化中，所有因子（交互项和PCA主成分）在滞后后都需要乘以市场冲击

### 13.9 第十一章节：替代投资组合构建方法（已实现）

#### 13.9.1 功能概述

系统实现了第十一章节的替代投资组合构建方法，针对事件簇1和2（舆情与主题炒作事件、宏观或结构性变革事件），使用绝对收益率投资组合重新建模，避免多空抵消问题。

#### 13.9.2 绝对收益率投资组合构建

**实现位置**：`baycup/portfolio_builder.py`

- **方法**：`build_absolute_return_portfolio()`
  - 对每只股票的收益率取绝对值，然后计算等权重平均
  - 公式：$R_{abs,t} = \frac{1}{N} \sum_{i=1}^{N} |R_{i,t}|$
  - 假设：对盈利股票做多，对亏损股票做空，统一使用绝对收益率

- **方法**：`build_absolute_return_portfolio_for_event()`
  - 为特定事件窗口期构建绝对收益率投资组合
  - 调用 `build_absolute_return_portfolio()` 方法

#### 13.9.3 面板数据构建器扩展

**实现位置**：`baycup/panel_data_builder.py`

- **参数扩展**：
  - `build_panel_data()` 方法添加 `portfolio_type` 参数（默认：'equal_weight'）
  - 支持 'equal_weight'（等权重）和 'absolute_return'（绝对收益率）两种类型
  - `build_portfolio_returns_for_event()` 方法也添加了 `portfolio_type` 参数

#### 13.9.4 替代建模方法

**实现位置**：`baycup/volatility_analyzer.py`

- **方法**：`fit_alternative_models_for_clusters_1_2()`
  - 专门针对事件簇1和2进行替代建模
  - 使用绝对收益率投资组合重新构建面板数据
  - 使用GJR-GARCH-JD模型对绝对收益率序列建模
  - 返回替代模型结果（模型对象、参数、AIC/BIC等）

#### 13.9.5 模型对比分析

**实现位置**：`baycup/volatility_analyzer.py`

- **方法**：`_compare_models()`
  - 对比基准模型（等权重投资组合）和替代模型（绝对收益率投资组合）
  - 对比指标：
    - AIC/BIC值及其改进幅度
    - AIC/BIC改进百分比
    - 模型参数对比
    - 模型选择建议（基于指定准则）

#### 13.9.6 集成到分析流程

- **调用方式**：
  - 在 `fit_models_by_cluster()` 方法中，当 `enable_alternative_approach=True` 且处理簇1或2时，自动调用替代建模方法
  - 需要提供 `events_json_path` 和 `clustering_results_path` 参数用于重新构建面板数据

- **结果保存**：
  - 在 `model_results_cluster_{cluster_id}.json` 中保存替代方法的详细结果和对比分析
  - 在 `model_summary.csv` 中添加替代方法的摘要信息（AIC/BIC、改进幅度、建议等）
  - 在 `model_summary.txt` 中添加替代方法的文本摘要

#### 13.9.7 命令行接口

**参数**：`--enable-alternative-approach`
- 启用第十一章节的替代投资组合方法（仅针对事件簇1和2）
- 默认：启用（True）
- 启用时会自动应用中心化处理（按Event_ID分组去均值）
- 簇1强制要求：必须启用，以确保遵循建模.md (594-597)的设计要求

#### 13.9.8 绝对收益率序列的中心化处理（已实现）

**实现位置**：`baycup/panel_data_builder.py`

- **方法**：`center_portfolio_returns_by_event()`
  - 对绝对收益率投资组合序列进行中心化处理（按Event_ID分组去均值）
  - 根据建模.md (594-597)的要求，满足GARCH模型对残差均值为零的要求
  - 公式：R_{abs,t,centered} = R_{abs,t} - mean(R_{abs,t} | Event_ID)
  - 使用pandas的`groupby('Event_ID')`和`transform()`方法实现分组去均值
  - 支持保留原始序列到`Portfolio_Return_Original`列

- **集成到面板数据构建**：
  - 在`build_panel_data()`方法中添加了三个新参数：
    - `center_absolute_returns`: bool，默认True（簇1强制要求）
    - `demean_groupby_column`: str，默认'Event_ID'（簇1强制要求）
    - `preserve_original_returns`: bool，默认True
  - 当`portfolio_type='absolute_return'`且`center_absolute_returns=True`时，自动应用中心化处理
  - 在整合市场环境指标后、返回面板数据前进行中心化处理

- **验证逻辑**：
  - 中心化处理后自动验证每个Event_ID分组的均值是否接近0（容差：1e-10）
  - 输出日志显示每个事件的中心化处理状态
  - 如果保留原始序列，在日志中说明

- **在替代建模中的应用**：
  - `fit_alternative_models_for_clusters_1_2()`方法中显式传递中心化参数
  - 确保簇1和簇2使用绝对收益率投资组合时自动应用中心化处理
  - 验证中心化处理结果，确保每个事件的均值接近0

#### 13.9.9 使用示例

```bash
# 启用替代方法（默认启用，中心化处理自动应用）
uv run python -m baycup.volatility_analyzer \
    --events-json events.json \
    --clustering-results output/second_round/clustering_results.csv \
    --events-dir output/events \
    --output-dir output/volatility_models \
    --enable-alternative-approach
```

**输出结果**：
- 在 `model_results_cluster_1.json` 和 `model_results_cluster_2.json` 中包含 `alternative_approach` 字段
- 包含替代模型的AIC/BIC、参数、对比分析结果
- 在 `model_summary.csv` 中包含 `alternative_aic`、`alternative_bic`、`aic_improvement`、`bic_improvement`、`alternative_recommendation` 列
- 在 `panel_data_cluster_1.csv` 和 `panel_data_cluster_2.csv` 中：
  - `Portfolio_Return`列：已中心化处理的绝对收益率序列（每个Event_ID分组的均值为0）
  - `Portfolio_Return_Original`列：原始绝对收益率序列（中心化前），便于对比分析

#### 13.9.10 结果保存增强（已实现）

**实现位置**：`baycup/volatility_analyzer.py`

- **优化尝试参数完整保存**：
  - 在 `save_results()` 方法中，为每个优化尝试保存完整的GARCH参数信息
  - 包括：`params`（参数估计值、标准误、t统计量、p值）、`conditional_volatility`（条件波动率序列）、`standardized_residuals`（标准化残差序列）、`diagnostics`（诊断统计信息）
  - 特别保存 `best_attempt_params` 字段，方便直接访问最优尝试的参数
  - 所有参数格式与基准模型保持一致，包含完整的统计信息

- **best_model参数保存**：
  - 修复了 `best_model` 只保存 `model_name`、`aic`、`bic` 的问题
  - 现在同时保存完整的 `params` 字段，包含所有GARCH参数

- **条件波动率和残差序列保存**：
  - 实现 `_save_model_sequences()` 方法，保存所有模型的时间序列数据
  - 为基准模型、最佳模型、最优优化尝试、替代方法分别保存：
    - 条件波动率序列（`conditional_volatility`）
    - 标准化残差序列（`standardized_residuals`）
  - 保存为CSV格式，包含日期列（如果有）
  - 文件路径：`output/volatility_models/sequences/cluster_{label}/`

- **诊断统计信息保存**：
  - 为每个优化尝试保存模型诊断统计信息
  - 包括：Jarque-Bera检验（残差正态性检验）、ARCH效应检验（Ljung-Box检验）
  - 保存到JSON文件中，便于后续分析

### 13.10 可视化模块

#### 13.10.1 VolatilityVisualizer类

**实现位置**：`baycup/volatility_visualizer.py`

系统实现了 `VolatilityVisualizer` 类，提供5种可视化方法：

1. **`plot_optimization_comparison()`** - 优化尝试对比图
   - 生成4个子图：AIC值对比、BIC值对比、AIC改进幅度、BIC改进幅度
   - 使用水平柱状图展示所有优化尝试的对比
   - 颜色编码：改进为正用绿色，改进为负用橙色
   - 输出：PNG格式，300 DPI

2. **`plot_model_parameters()`** - 模型参数对比图
   - 对比基准模型、最佳模型、最优优化尝试的主要GARCH参数
   - 参数包括：omega、alpha[1]、gamma[1]、beta[1]、nu
   - 使用分组柱状图展示
   - 输出：PNG格式，300 DPI

3. **`plot_alternative_comparison()`** - 替代方法对比图（仅聚类1和2）
   - 对比基准模型（等权重投资组合）和替代模型（绝对收益率投资组合）
   - 包含：AIC/BIC对比、改进幅度对比、参数对比、模型选择建议
   - 4个子图布局，清晰展示对比结果
   - 输出：PNG格式，300 DPI

4. **`plot_conditional_volatility()`** - 条件波动率序列图
   - 时间序列图展示条件波动率的动态变化
   - 支持日期轴（如果有面板数据）
   - 使用填充区域增强视觉效果
   - 输出：PNG格式，300 DPI

5. **`plot_residuals_diagnostics()`** - 残差诊断图
   - 2x2布局，包含3个子图：
     - 标准化残差时序图：按时间排序绘制，避免连线混乱，包含95%置信区间参考线
     - 标准化残差分布直方图：带标准正态分布曲线（红色），但不显示图例标注
     - Q-Q图（正态性检验）：用于检验残差的正态性
   - 全面诊断模型残差的质量
   - 输出：PNG格式，300 DPI

**技术特性**：
- 使用SimHei字体确保中文正确显示
- 所有图表使用统一的颜色方案和样式
- 自动处理缺失数据和异常值
- 图表保存到 `output/volatility_models/plots/` 目录

#### 13.10.2 可视化集成

**实现位置**：`baycup/volatility_analyzer.py`

- 在 `save_results()` 方法中自动调用 `_generate_visualizations()` 方法
- 为每个聚类类别自动生成所有适用的可视化图表
- 根据聚类类别和结果可用性智能选择要生成的图表：
  - 所有聚类：优化对比图（如果有优化结果）、参数对比图、条件波动率图、残差诊断图
  - 聚类1和2：额外生成替代方法对比图

### 13.11 HTML可视化报告

#### 13.11.1 报告生成功能

**实现位置**：`baycup/volatility_analyzer.py`

系统为每个聚类类别自动生成HTML可视化报告，包含：

- **概览部分**：
  - 聚类标签、数据行数、事件数量
  - 最佳模型名称、AIC/BIC值

- **基准模型结果**：
  - 完整的参数表格（参数、标准误、t统计量、p值）
  - 使用表格格式清晰展示

- **扩展模型结果**：
  - 所有扩展模型的对比表格
  - 包含模型名称、AIC、BIC、X因子列表

- **优化策略结果**（如果适用）：
  - 最优尝试信息、AIC改进幅度
  - 所有优化尝试的详细对比表格
  - 嵌入优化对比图（PNG）
  - 嵌入参数对比图（PNG）
  - PCA信息（如果有）

- **替代方法结果**（仅聚类1和2）：
  - 替代模型参数、AIC/BIC值
  - 模型对比分析（改进幅度、建议）
  - 嵌入替代方法对比图（PNG）

- **模型诊断**：
  - 嵌入条件波动率序列图（PNG）
  - 嵌入残差诊断图（PNG）

- **数据下载链接**：
  - 链接到详细JSON数据文件
  - 链接到面板数据CSV文件
  - 链接到时间序列数据CSV文件（如果有）

#### 13.11.2 报告样式特性

- 使用Bootstrap 5.1.3样式框架
- 响应式设计，支持移动设备查看
- 颜色编码：改进为正用绿色，改进为负用橙色
- 表格可滚动，支持大量数据
- 清晰的章节分隔和导航
- 使用SimHei字体确保中文正确显示

#### 13.11.3 安全格式化

**实现位置**：`baycup/volatility_analyzer.py`

- 实现 `_format_number()` 方法，统一处理数值格式化
- 避免f-string格式化说明符中的条件表达式错误
- 统一处理NaN、inf和非数值类型
- 确保所有数值在HTML中正确显示

**文件组织**：
```
output/volatility_models/
├── model_results_cluster_{n}.json      # 详细JSON数据
├── panel_data_cluster_{n}.csv          # 面板数据
├── plots/                               # 图表目录
│   ├── cluster_{n}_optimization_comparison.png
│   ├── cluster_{n}_parameters_comparison.png
│   ├── cluster_{n}_alternative_comparison.png
│   ├── cluster_{n}_conditional_volatility.png
│   └── cluster_{n}_residuals_diagnostics.png
├── sequences/                           # 时间序列数据
│   └── cluster_{n}/
│       ├── baseline_sequences.csv
│       ├── best_model_sequences.csv
│       ├── best_optimization_{name}_sequences.csv
│       └── alternative_approach_sequences.csv
└── reports/                             # HTML报告
    └── cluster_{n}_report.html
```

### 13.12 接口规范

#### 13.12.1 命令行接口

```bash
uv run python -m baycup.volatility_analyzer \
    --events-json events.json \
    --clustering-results output/second_round/clustering_results.csv \
    --events-dir output/events \
    --output-dir output/volatility_models \
    [--market-structure-code "5"] \
    [--interbank-maturity "1d"] \
    [--criterion "aic"] \
    [--disable-optimization] \
    [--features-csv output/second_round/features.csv] \
    [--enable-alternative-approach]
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

#### 13.12.2 Python API

```python
from baycup.volatility_analyzer import VolatilityAnalyzer

analyzer = VolatilityAnalyzer()

# 构建面板数据
panel_data_by_cluster = analyzer.panel_builder.build_panel_data(
    events_json_path="events.json",
    clustering_results_path="output/second_round/clustering_results.csv",
    events_dir="output/events",
    market_structure_code="5",
    interbank_maturity="1d",
)

# 估计模型（启用优化策略和替代方法）
model_results_by_cluster = analyzer.fit_models_by_cluster(
    panel_data_by_cluster=panel_data_by_cluster,
    criterion="aic",
    enable_optimization=True,
    features_csv_path="output/second_round/features.csv",
    events_dir="output/events",
    enable_alternative_approach=True,
    events_json_path="events.json",
    clustering_results_path="output/second_round/clustering_results.csv",
    market_structure_code="5",
    interbank_maturity="1d",
)

# 保存结果
analyzer.save_results(
    output_dir="output/volatility_models",
    panel_data_by_cluster=panel_data_by_cluster,
    model_results_by_cluster=model_results_by_cluster,
)
```

## 14. 第三问：事件驱动型投资策略

### 14.1 功能概述

第三问实现了完整的事件驱动型投资策略系统，包括监督分类模型、变量预测、波动率计算、投资策略优化和回测系统。系统能够基于事件早期特征（前3天数据）预测事件类型，并据此构建动态投资策略。

### 14.2 核心模块

#### 14.2.1 GARCH参数加载器（GARCHParameterLoader）

**功能**：从JSON文件加载三个聚类的GARCH模型参数

**实现位置**：`baycup/garch_parameter_loader.py`

**主要功能**：
- 从`GARCH参数.json`（根目录）加载参数
- 参数名称映射：将JSON中的参数名称映射到标准名称
  - `Const` → `c`（均值方程常数项）
  - `Port...urn[1]` → `phi_1`（均值方程AR(1)系数）
  - `Event_Intensity` → `delta_intensity`（簇0的外部变量系数）
  - `Interaction_4_Lag1` → `delta_interaction`（簇2的外部变量系数）
  - 其他GARCH参数（omega, alpha, gamma, beta, nu）
- 验证必需参数完整性
- 支持按聚类标签获取参数

**接口**：
- `load_parameters()`: 加载所有聚类的参数
- `get_cluster_parameters(cluster_label)`: 获取指定聚类的参数

#### 14.2.2 早期特征提取器（EarlyFeatureExtractor）

**功能**：提取事件的18个早期特征（前3天数据）

**实现位置**：`baycup/early_feature_extractor.py`

**特征分类**：
1. **类别一：初始冲击快照**（T=1即可获得）
   - F1: Initial Intensity (I_E(t₀))
   - F2: Initial Breadth (B_E(t₀))
   - F3: Initial Signal Quality (Y_E(t₀)⁽¹⁾)
   - F4: Initial Dispersion (Y_E(t₀)⁽⁴⁾)
   - F5: Initial Skewness Proxy (QS_E(t₀))

2. **类别二：早期动态演化**（T=3时可获得）
   - F6: Intensity Growth Rate
   - F7: Breadth Expansion
   - F8: Signal Quality Stability
   - F9: Early Average Intensity
   - F10: Early Intensity Volatility

3. **类别三：事件发生期的市场环境**（T=0即可获得）
   - F11: VIX at t₀（市场恐慌情绪）
   - F12: 市场整体换手率
   - F13: 市场平均市盈率

4. **类别四：互动与比例型特征**
   - F14: 早期信号纯度 (Y_E(t₀)⁽¹⁾ / I_E(t₀))
   - F15: 强度-离散度比 (I_E(t₀) / Y_E(t₀)⁽⁴⁾)
   - F16: 龙头股主导性（估计值）

5. **类别五：成分股静态特征**
   - F17: 平均市值（需要额外数据源）
   - F18: 平均估值水平（平均P/E Ratio）

**技术特性**：
- 自动处理非交易日（周末/节假日）情况
- 当数据第一行日期与理论t₀不匹配时，使用数据第一行作为实际t₀
- 支持批量特征提取
- 集成市场环境数据加载

**接口**：
- `extract_early_features()`: 提取单个事件的早期特征
- `extract_features_batch()`: 批量提取多个事件的早期特征

#### 14.2.3 监督分类模型训练器（ClassifierTrainer）

**功能**：训练XGBoost/LightGBM分类器，预测事件聚类标签

**实现位置**：`baycup/classifier_trainer.py`

**主要功能**：
- 支持XGBoost和LightGBM两种模型
- 网格搜索超参数优化
- 交叉验证评估
- 特征重要性分析
- 模型保存和加载
- 评估指标输出（准确率、精确率、召回率、F1分数、混淆矩阵等）
- **过拟合控制**：
  - 降低模型复杂度（减少树的数量和深度）
  - 增加正则化（L1和L2正则化）
  - 增加子采样和特征采样

**超参数网格**（已优化以防止过拟合）：
- `n_estimators`: [50, 100, 150]（减少树的数量）
- `max_depth`: [3, 4, 5]（减少树的深度）
- `learning_rate`: [0.05, 0.1, 0.15]（降低学习率）
- `subsample`: [0.8, 0.9]（增加子采样）
- `colsample_bytree`: [0.8, 0.9]（增加特征采样）
- `reg_alpha`: [0.1, 0.5]（L1正则化）
- `reg_lambda`: [1.0, 2.0]（L2正则化）

**接口**：
- `train_classifier()`: 训练分类器
- `predict()`: 预测聚类标签
- `predict_proba()`: 预测聚类概率
- `save_model()`: 保存模型
- `load_model()`: 加载模型

#### 14.2.4 Event_Intensity预测器（IntensityPredictor）

**功能**：针对簇0事件，预测Event_Intensity值

**实现位置**：`baycup/intensity_predictor.py`

**主要功能**：
- 使用特定特征子集（F1, F2, F3, F4, F6, F7, F9, F10, F14, F15）进行预测
- 目标变量：`mean(I_E(t))`（事件窗口期内所有日期的平均强度）
- 支持XGBoost和LightGBM回归模型
- 网格搜索超参数优化
- 评估指标：R²、MAE、RMSE
- **过拟合控制**：与分类器相同的复杂度降低策略

**超参数网格**（已优化以防止过拟合）：
- 与分类器相同的超参数网格配置

**接口**：
- `train_predictor()`: 训练预测器
- `predict()`: 预测Event_Intensity
- `save_model()`: 保存模型
- `load_model()`: 加载模型

#### 14.2.5 波动率递归预测器（VolatilityForecaster）

**功能**：递归预测GARCH波动率

**实现位置**：`baycup/volatility_forecaster.py`

**主要功能**：
- **初始化阶段**（t₀+2日收盘后）：
  - 计算前3天的组合收益率序列
  - 计算t₀+2日的残差：ε_{t₀+2} = R_{p,t₀+2} - (c + φ₁ * R_{p,t₀+1})
  - 计算初始方差：σ²_{t₀+2} = Var(R_{p,t₀}, R_{p,t₀+1}, R_{p,t₀+2})

- **预测阶段**（t₀+3日及以后）：
  - 根据聚类类别，使用对应的GARCH方程
  - **簇0**：σ²_{t+1} = ω + (α + γ*I_t)*ε²_t + β*σ²_t + δ_intensity * Event_Intensity_{t+1}
  - **簇1**：σ²_{t+1} = ω + (α + γ*I_t)*ε²_t + β*σ²_t
  - **簇2**：σ²_{t+1} = ω + (α + γ*I_t)*ε²_t + β*σ²_t + δ_interaction * Interaction_4_{t+1}

- **Interaction_4计算**（簇2）：
  - Interaction_4_t = B_E(1) * (1 / (t - t₀ + 1))

**技术特性**：
- 类型安全：使用`safe_float()`方法确保所有值都是标量float
- 详细的类型验证和错误信息
- 支持不同簇的外部变量计算

**接口**：
- `initialize_variance()`: 初始化方差
- `forecast_variance()`: 递归预测下一日方差
- `compute_interaction_4()`: 计算Interaction_4值（簇2）
- `forecast_volatility_series()`: 预测整个事件窗口的波动率序列

#### 14.2.6 投资策略优化器（StrategyOptimizer）

**功能**：均值-方差-CVaR优化，考虑交易成本

**实现位置**：`baycup/strategy_optimizer.py`

**优化目标**：
- 最大化经交易成本调整后的预期夏普比率
- 约束条件：
  - 权重约束：Σ w_i = 1（满仓操作）
  - CVaR约束：CVaR_{95%}(R_{p, t+1}) ≤ L_max（L_max=3%）

**主要功能**：
- CVaR计算（条件风险价值）
- 方向性信号计算（基于前3天平均异常收益）
- 交易成本考虑（0.05%）
- 当CVaR超过限制时自动降低仓位

**接口**：
- `optimize_portfolio()`: 优化投资组合权重
- `compute_cvar()`: 计算条件风险价值
- `compute_directional_signal()`: 计算方向性信号

#### 14.2.7 回测系统（Backtester）

**功能**：完整的事件驱动交易工作流，包括止损机制

**实现位置**：`baycup/backtester.py`

**工作流程**：
1. **观察期**（t₀ ~ t₀+2）：收集数据，不交易
2. **决策时刻**（t₀+2收盘后）：
   - 使用分类器预测聚类标签k̂
   - 初始化波动率（计算σ²_{t₀+2}）
   - 预测Event_Intensity（簇0）或计算Interaction_4（簇2）
   - 计算方向性信号
3. **动态优化**（从t₀+3开始，每日收盘后）：
   - 获取当日组合收益率和残差
   - 预测下一日方差
   - 优化权重
   - 执行交易
4. **风险监控**：
   - 监控累计回撤
   - 止损机制：如果累计回撤触及-8%，立即清仓并终止交易

**技术特性**：
- 类型安全：使用`safe_float()`方法确保所有值都是标量float
- 处理聚类标签3的情况（映射到簇1）
- 详细的类型验证和错误处理
- 支持批量回测多个事件
- **使用真实组合收益率**：通过`PanelDataBuilder.build_portfolio_returns_for_event()`构建真实的等权重组合收益率，而不是使用intensity（绝对值）作为代理

**关键修复**：
- **修复100%胜率问题**：将回测系统中使用intensity（绝对值）作为收益率代理的代码替换为使用真实的等权重组合收益率
  - 修复位置：`ThirdRoundAnalyzer.run_backtest()`和`ThirdRoundAnalyzer.prepare_events_for_backtest()`方法
  - 修复前：使用`intensity = mean(|AR|)`作为收益率，导致所有收益率都是非负的，胜率100%
  - 修复后：使用真实的等权重组合收益率`R_{p,t} = (1/N) * Σ R_{i,t}`，收益率包含正负值，胜率回归正常范围
  - 影响：回测结果现在能真实反映策略表现，不再出现虚假的100%胜率

**回测指标**：
- 累计收益率
- 最大回撤（计算方式：`min(cumulative_returns - running_max)`，表示最坏情况的绝对回撤值）
- 夏普比率
- 胜率（修复后回归正常范围，不再是100%）
- 交易次数和交易成本

**接口**：
- `backtest_event()`: 回测单个事件
- `backtest_multiple_events()`: 回测多个事件

#### 14.2.7.1 回测结果分析器（BacktestAnalyzer）

**功能**：对回测结果进行统计分析，生成综合报告

**实现位置**：`baycup/backtest_analyzer.py`

**主要功能**：
- **按聚类分组分析**：
  - 区分活跃事件（`num_trades > 0`）和非活跃事件（`num_trades == 0`）
  - 仅对活跃事件计算收益和风险指标
  - 统计每个聚类的活跃事件数和非活跃事件数
- **按时间分组分析**：按事件开始日期分组统计
- **收益分布分析**：计算收益的统计分布（均值、标准差、分位数、偏度、峰度、VaR、CVaR）
- **交易行为分析**：统计交易次数、持仓时间、换手率等
- **风险指标分析**：计算波动率、下行波动率、最大回撤等

**关键修复**：
- 修复了活跃事件判断逻辑：从`total_return != 0`改为`num_trades > 0`，确保正确识别有交易的事件
- 修复了HTML报告生成错误：确保所有指标元组包含三个元素（标签、键、格式化函数）

**输出**：
- `backtest_analysis.json`: 完整的分析结果（JSON格式）
- 包含按聚类、按时间、收益分布、交易行为、风险指标等维度的统计

#### 14.2.7.2 回测结果可视化器（BacktestVisualizer）

**功能**：生成回测结果的可视化图表

**实现位置**：`baycup/backtest_visualizer.py`

**主要功能**：
- **`plot_cumulative_returns()`** - 绘制累计收益曲线
  - 按事件绘制累计收益曲线
  - 按聚类分组绘制平均累计收益
  - 支持多事件对比展示
- **`plot_drawdown()`** - 绘制回撤曲线
  - 计算并展示每个事件的回撤序列
  - 使用百分比显示回撤幅度
- **`plot_position_weights()`** - 绘制持仓权重变化
  - 展示每个事件的持仓权重时间序列
  - 仅显示有持仓的事件（权重大于1%）
  - 支持多事件网格布局展示（最多12个事件）
- **`plot_return_distribution()`** - 绘制收益分布直方图
  - 展示总收益率的分布情况
  - 包含统计信息（均值、中位数、标准差等）
- **`plot_cluster_comparison()`** - 绘制聚类对比图
  - 按聚类分组对比各项指标
  - 包含收益率、夏普比率、最大回撤等
- **`plot_temporal_analysis()`** - 绘制时间序列分析图
  - 按时间分组展示策略表现
  - 识别策略表现的时间趋势
- **`plot_trade_analysis()`** - 绘制交易分析图
  - 展示交易次数分布
  - 分析交易行为模式

**技术特性**：
- 使用SimHei字体确保中文正确显示
- 所有图表使用统一的颜色方案和样式
- 自动处理缺失数据和异常值
- 图表保存为PNG格式，300 DPI

#### 14.2.7.3 回测报告生成器（BacktestReportGenerator）

**功能**：生成回测结果的HTML可视化报告

**实现位置**：`baycup/backtest_report_generator.py`

**主要功能**：
- 生成包含所有分析结果的HTML报告
- 嵌入图表和可视化（通过base64编码嵌入PNG图片）
- 提供交互式数据展示
- 包含汇总统计、详细分析、图表展示等完整内容

**关键修复**：
- 修复了指标元组解包错误：确保所有指标元组包含三个元素（标签、键、格式化函数）

#### 14.2.8 第三问主分析器（ThirdRoundAnalyzer）

**功能**：整合所有模块，提供训练和回测接口

**实现位置**：`baycup/third_round_analyzer.py`

**主要功能**：
- **模型训练**：
  - 加载聚类结果和事件数据
  - 提取早期特征
  - **数据集划分**：新的划分方法（已替代时间分割）
    - **训练集**：聚类结果中的所有事件（97个事件，事件集内的事件）
    - **测试集**：从`events_summary.csv`中筛选的事件（B_E(1) >= 6 且 < 10）
    - 这些事件之前因为B_E(1) < 10而被剔除，但本身B_E(1) >= 6
    - 自动评估模型在测试集上的表现（如果提供了events_summary.csv）
  - 训练分类器、强度预测器和收益预测模型
  - 保存模型和评估指标
  - 保存测试集评估结果（`test_metrics_{model_type}.json`，如果提供了测试集）

- **回测执行**：
  - 加载训练好的模型
  - 准备回测数据
  - **测试集数据加载**：如果提供了`events_summary_path`且存在测试集事件，自动从`output/test_events`目录加载测试集事件数据
  - 执行回测（默认使用新策略：收益预测模型）
  - **交易成本设置**：显式设置为0.05%（0.0005），确保StrategyOptimizer和Backtester都使用正确的交易成本
  - 支持网格化回测（12种参数组合）
  - 生成汇总统计和分析报告

**命令行接口**：
- `--action`: 选择执行操作（all/train/backtest，默认：all）
- `--model-type`: 模型类型（xgboost/lightgbm，默认：xgboost）
- `--use-grid-search`: 启用网格搜索进行超参数优化（默认：False，使用默认超参数）
- `--no-skip-train-if-exists`: 强制重新训练（默认：如果模型已存在则跳过训练）
- `--events-summary`: events_summary.csv文件路径（默认：output/events/events_summary.csv，用于加载测试集事件）
- `--grid-backtest`: 启用网格化回测模式
- `--generate-test-events`: 重新分析测试集事件并保存到`output/test_events`目录
- `--use-original-strategy`: 使用原策略（简单符号判断方法）进行回测（默认：使用新策略）

**接口**：
- `train_models()`: 训练分类器、强度预测器和收益预测模型
  - 参数：`events_summary_path`（可选，用于加载测试集事件）
- `run_backtest()`: 执行回测（原策略）
- `run_backtest_with_return_prediction()`: 执行回测（新策略，收益预测模型）
- `run_grid_backtest()`: 执行网格化回测
- `generate_test_events()`: 重新分析测试集事件并保存

### 14.3 数据加载扩展

#### 14.3.1 市场环境数据获取

**实现位置**：`baycup/data_loader.py`

**新增方法**：
- `get_market_environment()`: 获取指定日期的市场环境数据
  - VIX（市场恐慌情绪）：银行间拆借利率 - 无风险利率
  - 市场整体换手率
  - 市场平均市盈率

- `get_stock_static_features()`: 获取股票静态特征
  - 平均市值（需要额外数据源，当前返回NaN）
  - 平均市盈率（使用市场平均值）

### 14.4 技术特性

#### 14.4.1 类型安全

- 所有模块都实现了严格的类型检查和转换
- 使用`safe_float()`方法统一处理各种输入类型
- 确保所有计算都使用标量float值，避免类型错误

#### 14.4.2 错误处理

- 详细的错误信息和堆栈跟踪
- 支持部分失败继续执行（批量处理时）
- 自动处理边界情况（非交易日、缺失数据等）

#### 14.4.3 健壮性增强

- 处理非交易日情况（周末/节假日）
- 处理聚类标签3的情况（映射到簇1）
- 数据清理和验证机制
- 支持缺失特征的处理

### 14.5 输出文件

#### 14.5.1 模型训练输出

- `classifier_{model_type}.pkl`: 分类器模型文件
- `classifier_metrics_{model_type}.json`: 分类器评估指标
- `intensity_predictor_{model_type}.pkl`: 强度预测器模型文件
- `intensity_metrics_{model_type}.json`: 强度预测器评估指标
- `return_predictor_{model_type}.pkl`: 收益预测模型文件（新建模设计第十八节）
- `return_metrics_{model_type}.json`: 收益预测模型评估指标（新建模设计第十八节）
- `test_metrics_{model_type}.json`: 测试集评估结果（如果提供了events_summary.csv）

#### 14.5.2 回测输出

- `backtest_summary.csv`: 回测结果汇总表
- `backtest_details.json`: 详细回测结果（包含每个事件的持仓、交易记录等）
- `backtest_summary_stats.json`: 汇总统计指标
- `backtest_analysis.json`: 完整的分析结果（按聚类、按时间、收益分布、交易行为、风险指标等）
- `backtest_report.html`: HTML可视化报告（包含所有分析结果和图表）

### 14.6 接口规范

#### 14.6.1 命令行接口

```bash
# 完整流程（训练模型 + 回测）
uv run python -m baycup.third_round_analyzer --action all

# 仅训练模型
uv run python -m baycup.third_round_analyzer --action train

# 仅执行回测（需要先有训练好的模型）
uv run python -m baycup.third_round_analyzer --action backtest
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

#### 14.6.2 Python API

```python
from baycup.third_round_analyzer import ThirdRoundAnalyzer

# 创建分析器
analyzer = ThirdRoundAnalyzer()

# 训练模型
analyzer.train_models(
    events_dir="output/events",
    clustering_results_path="output/second_round/clustering_results.csv",
    output_dir="output/third_round/models",
    model_type='xgboost',
    use_grid_search=True,
)

# 执行回测
summary_df = analyzer.run_backtest(
    events_json_path="events.json",
    events_dir="output/events",
    clustering_results_path="output/second_round/clustering_results.csv",
    models_dir="output/third_round/models",
    output_dir="output/third_round/backtest",
)
```

### 14.8 第三问新建模需求实现（建模补充修改）

根据 `documents/建模补充修改.md`，系统实现了以下扩展和改进：

#### 14.8.1 超参数网格化回测

**功能概述**：实现了超参数网格化回测功能，支持对L_max和交易成本进行批量组合测试。

**实现位置**：`baycup/grid_backtester.py`

**主要功能**：
- **参数网格生成**：
  - L_max取值：`[5%, 3%, 2%, 1.5%]` → `[-0.05, -0.03, -0.02, -0.015]`
  - 交易成本c取值：`[0.05%, 0.1%, 0.2%]` → `[0.0005, 0.001, 0.002]`
  - 共12种组合（4 × 3）
- **批量回测**：自动对所有参数组合执行回测
- **结果汇总**：生成CSV和JSON格式的结果文件，包含所有组合的回测指标
- **最佳参数识别**：自动识别平均收益率最高的参数组合

**接口**：
- `GridBacktester.generate_parameter_grid()`: 生成参数网格
- `GridBacktester.run_grid_backtest()`: 执行网格化回测
- `GridBacktester.save_grid_results()`: 保存结果

#### 14.8.2 数据集划分方法调整

**功能概述**：实现了新的数据集划分方法，抛弃时间分割，改为基于事件集和B_E(1)条件划分。

**实现位置**：`baycup/third_round_analyzer.py`

**数据集划分规则**：
- **训练集**：聚类结果中的所有事件（97个事件，事件集内的事件）
- **测试集**：从`events_summary.csv`中筛选的事件
  - 条件：`filtered=True` 且 `filter_reason` 包含 `B_E(1)=` 且 `B_E(1) >= 6` 且 `B_E(1) < 10`
  - 这些事件之前因为B_E(1) < 10而被剔除，但本身B_E(1) >= 6

**主要功能**：
- `_load_test_events()`: 从events_summary.csv加载测试集事件
  - 从filter_reason中提取B_E(1)值（使用正则表达式，更可靠的方法）
  - 回退方案：使用max_breadth字段（对于被过滤的事件，它存储的是B_E(1)）
  - 添加了注释说明max_breadth字段在不同情况下的含义
- `_filter_events_by_breadth()`: 根据B_E(1)筛选事件
- `generate_test_events()`: 重新分析测试集事件并保存到指定目录
  - 支持从`output/test_events`目录加载测试集事件数据
  - 使用真实的等权重组合收益率，而不是intensity代理

**测试集事件数据生成**：
- 新增`--generate-test-events`参数：重新分析测试集事件并保存到`output/test_events`目录
- 测试集事件使用真实的等权重组合收益率，通过`PanelDataBuilder.build_portfolio_returns_for_event()`构建

#### 14.8.3 权重约束优化

**功能概述**：修改了投资组合权重约束条件，允许权重和在[0.5, 1.0]之间。

**实现位置**：`baycup/strategy_optimizer.py`

**主要修改**：
- `optimize_portfolio()`方法：使用`scipy.optimize.minimize`进行优化
  - 目标函数：最大化经交易成本调整后的夏普比率
  - 约束条件：
    - 权重范围：`[0.5, 1.0]`
    - CVaR约束：`CVaR <= L_max`
  - 优化方法：SLSQP
  - 错误处理：包含启发式回退机制（二分法查找满足约束的最大权重）

**技术特性**：
- 自动处理优化失败情况
- 使用二分法作为回退策略
- 确保权重始终在[0.5, 1.0]范围内

#### 14.8.4 聚簇类型风险调整（已撤销）

**功能概述**：此功能已被撤销。对于聚簇类型0和2的事件，负向预期收益率保持原值，不再进行除以三的调整。

**历史说明**：
- 在v4.3版本中曾实现：对聚簇类型0和2的事件，负向预期收益率变为原来的1/3
- 在后续版本中已撤销此调整，恢复为使用原始预期收益率值

**实现位置**：`baycup/backtester.py`（相关代码已移除）

#### 14.8.5 网格化回测集成

**功能概述**：在`ThirdRoundAnalyzer`中集成了网格化回测功能，支持分别对训练集和测试集进行网格化回测。

**实现位置**：`baycup/third_round_analyzer.py`

#### 14.8.6 收益预测模型实现（建模设计第十八节）

**功能概述**：实现了收益预测模型，替代原有的简单符号判断方法，使用XGBoost回归模型预测事件收益率，并根据聚类类别进行调整。

**参考依据**：`documents/建模.md` 第895-919行（第十八节）

**实现位置**：
- `baycup/return_predictor.py`：收益预测模型模块
- `baycup/strategy_optimizer.py`：策略优化器扩展
- `baycup/backtester.py`：回测系统扩展
- `baycup/third_round_analyzer.py`：主分析器集成

**主要功能**：

1. **回退超参数调优**：
   - `ClassifierTrainer.train_classifier()`：默认`use_grid_search=False`，使用默认超参数
   - `IntensityPredictor.train_predictor()`：默认`use_grid_search=False`，使用默认超参数
   - 保留GridSearchCV代码结构（已注释），便于未来恢复
   - 符合建模.md第十八节要求：回退到无超参数调优版本

2. **收益预测模型（ReturnPredictor）**：
   - **模型类型**：XGBoost回归模型（XGBRegressor）
   - **训练数据**：训练集的97个事件
   - **因变量**：事件第四天（t₀+3）到窗口结束的平均日收益率
     - 计算公式：`mean(R_{p,t})` for `t ∈ [t₀+3, t_end]`
     - 其中`R_{p,t}`是等权重组合的日收益率
   - **自变量**：18个早期特征（F1-F18），在事件前3天即可计算
   - **模型接口**：
     - `prepare_training_data()`：准备训练数据（特征矩阵 + 目标变量）
     - `train_predictor()`：训练XGBoost回归模型（不使用GridSearchCV）
     - `predict()`：预测单个事件的预期平均收益率
     - `adjust_by_cluster()`：根据聚类类别调整收益率
     - `save_model()` / `load_model()`：模型保存和加载

3. **收益率调整机制**：
   - 聚类0（共识事件）：乘以1.2倍系数（收益预期较高）
   - 聚类1（炒作事件）：乘以0.8倍系数（收益预期保守）
   - 聚类2（宏观事件）：乘以1.1倍系数（中等预期）

4. **新策略实现**：
   - **原策略**：使用简单符号判断方法（`compute_directional_signal()`）
     - 基于前3天平均异常收益的符号（正/负）
     - 如果为正，设定+0.5%的预期收益；如果为负，设定-0.5%的预期收益
   - **新策略**：使用收益预测模型（`compute_predicted_return_signal()`）
     - 使用早期特征（F1-F18）输入收益预测模型，得到预测的平均日收益率
     - 根据聚类类别调整预测收益率（乘以相应系数）
     - 将调整后的收益率作为`μ_{t+1}`
   - **策略选择**：在`Backtester`中通过`use_predicted_return`参数选择（默认False，可通过参数启用）

5. **回测方法**：
   - `run_backtest_with_return_prediction()`：使用新策略进行回测
     - 分别在训练集和测试集上回测
     - 输出到`output/third_round/backtest_with_return_prediction/`
     - 包含`train/`和`test/`子目录
     - **测试集数据加载**：自动从`output/test_events`目录加载测试集事件数据（如果存在），确保测试集回测能够正常执行
     - **交易成本**：显式设置为0.05%（0.0005），确保StrategyOptimizer和Backtester都使用正确的交易成本

**技术特性**：
- 自动处理事件窗口长度不一致的情况
- 目标变量计算时自动跳过数据不足的事件（至少需要4天：前3天观察期 + 第4天开始交易）
- 支持模型保存和加载，便于后续使用
- 完整的评估指标输出（R²、MAE、RMSE、交叉验证R²等）

**命令行接口**：
- 默认使用新策略进行回测（符合建模.md第十八节要求）
- `--use-original-strategy`：切换到原策略
- `--events-summary`：默认路径为`output/events/events_summary.csv`
- `--use-grid-search`：默认False（不使用网格搜索）

**输出文件**：
- `return_predictor_{model_type}.pkl`：收益预测模型文件
- `return_metrics_{model_type}.json`：收益预测模型评估指标
- `backtest_with_return_prediction/train/`：训练集回测结果
- `backtest_with_return_prediction/test/`：测试集回测结果（如果有）


### 14.9 参考依据

- `documents/建模.md` 第605-917行：第三问完整建模设计
- `documents/建模补充修改.md`：第三问新建模需求
- `GARCH参数.json`（根目录）：GARCH模型参数文件

## 15. 实测功能

### 15.1 功能概述

实测功能实现了针对未来事件的完整分析流程，支持从事件JSON文件读取事件信息，自动完成事件分析、特征提取、聚类预测、波动率预测和投资组合收益率计算，并生成结构化的分析报告。

**设计原则**：默认参数完全满足实测需求，用户通常无需指定任何参数即可使用。

### 15.2 核心模块

#### 15.2.1 实测分析器（RealTestAnalyzer）

**功能**：实现完整的实测分析流程

**实现位置**：`baycup/real_test_analyzer.py`

**主要功能**：

1. **数据加载**
   - 默认使用新的实测数据路径（与回测功能分离）
   - 自动加载训练好的分类器、强度预测器和GARCH参数
   - 支持自定义数据路径（可选）

2. **完整分析流程**
   - **步骤1**：使用EventAnalyzer计算事件强度和广度（整个事件窗口）
     - **固定日期范围估计窗口**：使用固定日期范围（2024-01-01至2025-11-09）作为三因子模型估计窗口，符合实测建模文档要求
     - 所有股票使用相同的估计窗口日期范围，确保模型估计的一致性
     - 如果数据不足，会给出警告但继续使用可用数据
   - **步骤2-3**：提取前期窗口数据（前3个交易日）
   - **步骤4**：提取18个前期特征（F1-F18）
   - **步骤5**：使用分类器预测聚类标签（0/1/2）或使用强制指定的簇
     - 支持通过`force_cluster`参数强制指定聚类标签（0/1/2）
     - 默认值为None，表示自动使用分类器预测（保持原有行为）
     - 强制指定时，仍会计算并显示聚类概率分布（用于展示）
   - **步骤6**：根据聚类类型进行波动率预测
     - 聚类0：先预测Event_intensity，再预测波动率
     - 聚类1：直接使用基准GARCH模型
     - 聚类2：使用Interaction_4交互项
   - **步骤7-8**：构建投资组合并计算收益率（预测窗口）
   - **步骤9**：应用策略优化（根据波动率预测调整投资组合权重）
     - 集成`StrategyOptimizer`，根据波动率预测优化投资组合权重
     - 使用当日的波动率预测作为方差来优化当日权重（在实测场景中可以使用当日预测）
     - 预期收益率基于前3天的平均异常收益计算（使用`compute_directional_signal`方法）
     - 权重范围：[0.5, 1.0]，交易成本：0.05%，CVaR限制：3%
     - 计算优化后的投资组合收益率（考虑权重和交易成本）
     - 优化后的收益率会因聚类选择而不同（因为波动率预测不同）

3. **接口设计**
   - `analyze_from_json()`: 从JSON文件读取事件并分析（最简使用方式）
     - 支持`force_cluster`参数（Optional[int]），用于强制指定聚类标签
   - `analyze_real_test_event()`: 手动指定事件信息进行分析
     - 支持`force_cluster`参数（Optional[int]），用于强制指定聚类标签
     - 支持`estimation_start_date`参数（默认："2024-01-01"），估计窗口开始日期
     - 支持`estimation_end_date`参数（默认："2025-11-09"），估计窗口结束日期
     - 使用固定日期范围作为估计窗口，符合实测建模文档要求

**默认数据路径**（实测功能专用）：
- 股票交易数据：`all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv`
- 三因子模型数据：`三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv`
- 无风险利率数据：`无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv`
- 事件文件：`test_events.json`（根目录）

**模型文件路径**：
- 分类器：`output/third_round/models/classifier_xgboost.pkl`
- 强度预测器：`output/third_round/models/intensity_predictor_xgboost.pkl`
- GARCH参数：`documents/GARCH参数.json`

**策略优化器**：
- 已集成`StrategyOptimizer`，默认参数：
  - 交易成本：0.05%（0.0005）
  - CVaR限制：3%（0.03）
  - 置信水平：95%
  - 权重范围：[0.5, 1.0]

#### 15.2.2 实测报告生成器（RealTestReportGenerator）

**功能**：生成结构化的实测分析报告

**实现位置**：`baycup/real_test_report_generator.py`

**主要功能**：

1. **JSON报告生成**
   - 事件基本信息
   - 前期特征值（18个）
   - 类别判别结果（聚类标签、概率分布）
   - Event_intensity预测结果（如适用）
   - 波动率预测统计
   - 投资组合收益率统计（原始等权重收益率）
   - 优化后投资组合收益率统计（根据波动率预测调整权重后的收益率）
   - 关键指标统计（累计收益率、夏普比率、最大回撤等）
   - 优化信息（平均权重、交易次数、总交易成本等）

2. **CSV数据文件导出**
   - 波动率预测时间序列（日期、方差、波动率）
   - 投资组合收益率时间序列（日期、日收益率、累计收益率）
   - 优化后投资组合收益率时间序列（日期、优化后收益率、累计收益率、权重、CVaR）

3. **可视化图表生成**
   - 前期特征条形图（F1-F18）
   - 波动率预测时序图
   - 投资组合收益率时序图（日收益率和累计收益率）

**输出目录结构**：
```
output/real_test/
├── report.json                           # JSON报告
├── volatility_forecast.csv                # 波动率预测序列
├── portfolio_returns.csv                  # 投资组合收益率序列（原始等权重）
├── optimized_portfolio_returns.csv        # 优化后投资组合收益率序列
└── figures/
    ├── early_features.png                 # 前期特征图
    ├── volatility_forecast.png            # 波动率预测图
    └── portfolio_returns.png              # 投资组合收益率图
```

### 15.3 命令行接口

**实现位置**：`real_test.py`

**使用方式**：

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
  - 不同参数的结果建议保存在不同的输出目录（如：`output/real_test_0`、`output/real_test_1`、`output/real_test_2`）
  - 自动预测的结果保存在默认目录（`output/real_test`）

### 15.4 Python API

**使用示例**：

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

### 15.5 事件JSON格式

事件JSON文件格式：

```json
["事件开始日期", "事件结束日期", ["股票代码1", "股票代码2", ...], "事件描述"]
```

示例：

```json
["2025-11-10", "2026-05-10", ["300785.SZ", "002315.SZ", ...], "事件描述文本"]
```

### 15.6 技术特性

1. **日期处理**
   - 自动处理非交易日（周末、节假日）
   - 使用实际交易日进行窗口划分
   - 前期特征提取窗口：前3个交易日
   - 波动率预测窗口：第4个交易日开始至事件结束

2. **模型兼容性**
   - 自动加载训练好的模型文件
   - 处理模型文件缺失的情况（提供清晰的错误提示）
   - 支持不同聚类类型的波动率预测

3. **异常处理**
   - 数据缺失处理（某日某股票无数据）
   - 模型预测失败的处理
   - 文件读写异常处理
   - 提供清晰的错误信息和日志

4. **数据路径管理**
   - 实测功能使用独立的数据路径（与回测功能分离）
   - 保持向后兼容（回测功能不受影响）
   - 支持自定义数据路径

5. **强制指定聚类功能**
   - 支持通过`--force-cluster`参数强制指定判别类型时判定的簇
   - 默认值为None（自动决定），保持原有行为不变
   - 强制指定时，后续波动率预测、投资组合构建等步骤基于指定的簇进行
   - 建议将不同参数的结果保存在不同目录，便于对比分析

6. **固定日期范围估计窗口**
   - 支持使用固定日期范围（2024-01-01至2025-11-09）作为三因子模型估计窗口
   - 符合实测建模文档要求：使用固定日期范围拟合Fama-French三因子模型
   - 所有股票使用相同的估计窗口日期范围，确保模型估计的一致性
   - 如果数据不足，会给出警告但继续使用可用数据
   - 向后兼容：如果不提供固定日期范围，仍使用相对交易日数量方法

### 15.7 输出结果说明

**JSON报告**包含：
- 事件基本信息（日期、股票列表）
- 前期特征值（18个特征）
- 分类结果（预测聚类、概率分布）
- 波动率预测统计
- 投资组合收益率统计
- 关键指标（累计收益率、夏普比率、最大回撤等）

**CSV文件**包含时间序列数据，便于进一步分析。

**可视化图表**提供直观的结果展示。

### 15.8 参考依据

- `documents/实测建模文档.md`：实测功能需求说明
- `test_events.json`：实测事件JSON文件格式示例

## 16. 版本历史

| 版本 | 日期 | 作者 | 说明 |
|------|------|------|------|
| 1.0 | 2025-01-XX | AI Assistant | 初始版本（第一轮分析） |
| 2.0 | 2025-01-XX | AI Assistant | 添加第二轮分析功能（特征提取、聚类、分布拟合） |
| 2.1 | 2025-01-XX | AI Assistant | 添加聚类评估工具、三维PCA可视化、PCA载荷矩阵分析 |
| 2.2 | 2025-01-XX | AI Assistant | 添加分布拟合可视化功能、输出目录备份机制、优化图表布局和字体设置 |
| 3.0 | 2025-01-XX | AI Assistant | 添加第二问波动率预测模型（GJR-GARCH模型、面板数据构建、多因子扩展） |
| 3.1 | 2025-01-XX | AI Assistant | 改进模型选择逻辑：修复AIC/BIC提取、键名处理、错误处理，确保模型选择稳健性 |
| 3.2 | 2025-01-XX | AI Assistant | 实现第十节波动模型优化：事件簇0的3个优化尝试、事件簇1和2的2个优化尝试、PCA分析、交互项构造、面板数据缓存机制 |
| 3.3 | 2025-01-XX | AI Assistant | 完善第十节优化策略：事件簇1和2的所有因子（交互项和PCA主成分）相对于收益率序列滞后一期处理 |
| 3.4 | 2025-01-XX | AI Assistant | 实现市场冲击计算功能：事件簇1和2的所有因子在滞后后乘以本事件昨日的市场冲击 ε_{t-1}^2，正确处理事件边界 |
| 3.5 | 2025-01-XX | AI Assistant | 实现第十一章节替代投资组合构建方法：针对事件簇1和2，使用绝对收益率投资组合重新建模，避免多空抵消问题 |
| 3.6 | 2025-01-XX | AI Assistant | 实现绝对收益率序列的中心化处理：按Event_ID分组进行去均值处理，满足GARCH模型要求，簇1强制要求启用 |
| 3.7 | 2025-01-XX | AI Assistant | 增强结果保存和可视化：完整保存GARCH参数、条件波动率序列、诊断统计；创建可视化模块（5种图表）；生成HTML可视化报告 |
| 4.0 | 2025-01-XX | AI Assistant | 实现第三问事件驱动型投资策略：监督分类模型、Event_Intensity预测器、波动率递归预测、策略优化器、回测系统 |
| 4.1 | 2025-01-XX | AI Assistant | 修复回测分析器：修正活跃事件判断逻辑（从total_return != 0改为num_trades > 0），修复HTML报告生成错误 |
| 5.0 | 2025-11-15 | AI Assistant | 实现实测功能：RealTestAnalyzer、RealTestReportGenerator、real_test.py主程序，支持未来事件的完整分析流程 |
| 5.1 | 2025-11-15 | AI Assistant | 实测功能增强：添加`--force-cluster`参数，支持强制指定判别类型时判定的簇（0/1/2），默认None表示自动决定，保持向后兼容 |
| 5.2 | 2025-11-15 | AI Assistant | 实测功能完善：实现固定日期范围估计窗口支持，EventAnalyzer支持estimation_start_date和estimation_end_date参数，实测功能使用固定日期范围（2024-01-01至2025-11-09）作为三因子模型估计窗口，完全符合实测建模文档要求 |
| 5.3 | 2025-11-15 | AI Assistant | 实测功能策略优化集成：在RealTestAnalyzer中集成StrategyOptimizer，实现根据波动率预测调整投资组合权重的功能；使用当日的波动率预测来优化当日权重（而非前一日），确保不同聚类的波动率预测差异体现在优化结果中；更新报告生成器，包含优化后的收益率统计和CSV文件 |
| 4.2 | 2025-01-XX | AI Assistant | 过拟合控制：降低模型复杂度（减少树的数量和深度），增加正则化（L1/L2），实施数据集划分（训练集=聚类结果事件，测试集=B_E(1)>=6且<10的事件），添加测试集评估 |
| 4.3 | 2025-01-XX | AI Assistant | 实现第三问新建模需求：超参数网格化回测（12种参数组合）、数据集划分调整（训练集=聚类结果事件，测试集=B_E(1)>=6且<10的事件）、权重约束优化（[0.5,1.0]区间）、聚簇类型风险调整（类型0和2的负向收益率变为1/3）、测试集事件数据生成功能 |
| 4.4 | 2025-01-XX | AI Assistant | 修复统计口径问题：改进_load_test_events方法，从filter_reason中直接提取B_E(1)值（使用正则表达式），添加注释说明max_breadth字段含义；修复回测系统100%胜率问题：将使用intensity（绝对值）作为收益率代理的代码替换为使用真实的等权重组合收益率，修复位置包括run_backtest()和prepare_events_for_backtest()方法，确保回测结果真实反映策略表现 |
| 4.5 | 2025-01-XX | AI Assistant | 撤销聚簇类型风险调整：移除对聚簇类型0和2的事件负向预期收益率除以三的逻辑，恢复为使用原始预期收益率值 |
| 4.6 | 2025-01-XX | AI Assistant | 修复交易成本和测试集回测问题：显式设置交易成本为0.05%（0.0005），确保StrategyOptimizer和Backtester都使用正确的交易成本；修复测试集回测数据缺失问题，在run_backtest_with_return_prediction()方法中添加从output/test_events目录加载测试集事件数据的逻辑，确保测试集回测能够正常执行并生成结果 |

---

## 附录A：术语表

- **AR（Abnormal Return）**：异常收益率，股票实际收益率与模型预测收益率的差值
- **事件窗口（Event Window）**：事件发生后的影响期间
- **估计窗口（Estimation Window）**：用于估计三因子模型参数的历史期间
- **强度（Intensity）**：事件影响的平均强度，用平均绝对异常收益衡量
- **广度（Breadth）**：事件影响的股票数量

## 附录B：数据文件路径映射

```
工作目录/
├── all_stock_data_2015-2025_sorted/
│   └── all_stock_data_2015-2025_sorted.csv  # 股票交易数据（2015-11-02至2025-10-31）
├── 指标模型和无风险利率/
│   ├── 三因子模型指标/
│   │   └── 三因子模型指标(日)沪深A股/
│   │       └── STK_MKT_THRFACDAY.csv
│   └── 无风险利率文件/
│       └── TRD_Nrrate.csv
├── 日市场规模统计223317136(仅供南京财经大学使用)/
│   └── TRD_MKStructD.csv  # 日市场规模统计数据（第二问）
└── 银行间同业拆借数据日度数据224153156(仅供南京财经大学使用)/
    └── CMMPI_Uimd.csv  # 银行间同业拆借数据（第二问）
```


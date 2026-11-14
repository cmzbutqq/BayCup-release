"""事件强度与广度分析核心模块"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime

from .data_loader import DataLoader
from .data_preprocessor import DataPreprocessor
from .factor_model import FactorModelEstimator
from .event_window import EventWindow
from .impact_kernels import ImpactKernels


class EventAnalyzer:
    """事件强度与广度分析器"""
    
    def __init__(
        self,
        stock_data_path: str = "all_stock_data_2015-2025_sorted/all_stock_data_2015-2025_sorted.csv",
        factor_data_path: str = "指标模型和无风险利率/三因子模型指标/三因子模型指标(日)沪深A股/STK_MKT_THRFACDAY.csv",
        risk_free_rate_path: str = "指标模型和无风险利率/无风险利率文件/TRD_Nrrate.csv",
    ):
        """
        初始化事件分析器
        
        Parameters
        ----------
        stock_data_path : str
            股票交易数据文件路径（单个CSV文件）
        factor_data_path : str
            三因子模型数据文件路径
        risk_free_rate_path : str
            无风险利率数据文件路径
        """
        self.data_loader = DataLoader(
            stock_data_path=stock_data_path,
            factor_data_path=factor_data_path,
            risk_free_rate_path=risk_free_rate_path,
        )
        self.preprocessor = DataPreprocessor()
        self.factor_estimator = FactorModelEstimator()
        self.window_determiner = EventWindow()
    
    def calculate_event_intensity_breadth(
        self,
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
    ) -> pd.DataFrame:
        """
        计算事件强度序列和广度序列及所有核函数
        
        Parameters
        ----------
        stock_codes : List[str]
            股票代码列表（含交易所前缀）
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
        
        Returns
        -------
        pd.DataFrame
            包含 date, intensity, breadth, kernel_0 到 kernel_5 列的DataFrame
        """
        # 参数验证
        self._validate_inputs(
            stock_codes=stock_codes,
            event_start_date=event_start_date,
            event_estimated_end_date=event_estimated_end_date,
            estimation_window=estimation_window,
        )
        
        # 转换日期
        event_start_dt = pd.to_datetime(event_start_date)
        event_est_end_dt = pd.to_datetime(event_estimated_end_date)
        
        # 确定估计窗口的日期范围
        # 如果提供了固定日期范围，使用固定日期范围；否则使用相对交易日数量
        use_fixed_date_range = (estimation_start_date is not None and estimation_end_date is not None)
        
        if use_fixed_date_range:
            # 使用固定日期范围
            est_start_dt = pd.to_datetime(estimation_start_date)
            est_end_dt = pd.to_datetime(estimation_end_date)
            # 数据加载的开始日期：使用估计窗口开始日期（或更早，以确保有足够数据）
            data_load_start_date = est_start_dt.strftime("%Y-%m-%d")
            print(f"使用固定日期范围作为估计窗口: {estimation_start_date} 至 {estimation_end_date}")
        else:
            # 使用相对交易日数量（原有逻辑）
            # 计算估计窗口的开始日期（事件开始日期前estimation_window个交易日）
            # 需要加载足够的历史数据
            est_start_dt = event_start_dt - pd.Timedelta(days=estimation_window * 2)
            est_end_dt = event_start_dt
            data_load_start_date = est_start_dt.strftime("%Y-%m-%d")
        
        # 扩展事件窗口结束日期，以覆盖所有股票可能的窗口终点
        extended_end_date = (
            event_est_end_dt + pd.Timedelta(days=stability_test_window * 2)
        ).strftime("%Y-%m-%d")
        
        # 步骤1: 加载数据
        print("正在加载数据...")
        stock_data = self.data_loader.load_stock_data(
            stock_codes=stock_codes,
            start_date=data_load_start_date,
            end_date=extended_end_date,
        )
        
        factor_data = self.data_loader.load_factor_data(
            start_date=data_load_start_date,
            end_date=extended_end_date,
            factor_type=factor_type,
        )
        
        risk_free_rate_data = self.data_loader.load_risk_free_rate(
            start_date=data_load_start_date,
            end_date=extended_end_date,
        )
        
        # 步骤2: 数据对齐和预处理
        print("正在预处理数据...")
        stock_data_aligned, factor_data_aligned, rf_data_aligned = (
            self.preprocessor.align_dates(stock_data, factor_data, risk_free_rate_data)
        )
        
        # 填充缺失值
        factor_data_aligned = self.preprocessor.fill_missing_values(
            factor_data_aligned, method="ffill"
        )
        rf_data_aligned = self.preprocessor.fill_missing_values(
            rf_data_aligned, method="ffill"
        )
        
        # 步骤3: 计算收益率
        stock_data_with_returns = self.preprocessor.calculate_returns(
            stock_data_aligned, price_col="close"
        )
        
        # 步骤4: 创建合并数据框
        merged_data = self.preprocessor.create_merged_dataframe(
            stock_data_with_returns,
            factor_data_aligned,
            rf_data_aligned,
        )
        
        # 获取所有交易日索引（转换为datetime类型）
        unique_dates = pd.to_datetime(sorted(merged_data["date"].unique()))
        trading_dates = pd.DatetimeIndex(unique_dates).sort_values()
        
        # 步骤5: 对每只股票估计三因子模型并计算异常收益率
        print("正在估计三因子模型和计算异常收益率...")
        ar_dict = {}
        model_params_dict = {}
        
        for stock_code in stock_codes:
            try:
                # 获取估计窗口数据
                if use_fixed_date_range:
                    # 使用固定日期范围
                    # 找到估计窗口开始和结束日期在交易日中的位置
                    est_start_dates = trading_dates[trading_dates >= est_start_dt]
                    est_end_dates = trading_dates[trading_dates <= est_end_dt]
                    
                    if len(est_start_dates) == 0 or len(est_end_dates) == 0:
                        print(f"警告: 股票 {stock_code} 在估计窗口日期范围内无数据")
                        print(f"  估计窗口: {estimation_start_date} 至 {estimation_end_date}")
                        continue
                    
                    est_start_idx = trading_dates.get_loc(est_start_dates[0])
                    est_end_idx = trading_dates.get_loc(est_end_dates[-1]) + 1  # +1因为切片是左闭右开
                    
                    # 确保开始索引小于等于结束索引
                    if est_start_idx >= est_end_idx:
                        print(f"错误: 股票 {stock_code} 的估计窗口无效（开始索引 >= 结束索引）")
                        print(f"  估计窗口: {estimation_start_date} 至 {estimation_end_date}")
                        continue
                    
                    # 获取估计窗口的日期范围
                    est_window_dates = trading_dates[est_start_idx:est_end_idx]
                    est_window_length = len(est_window_dates)
                    
                    if est_window_length < 30:
                        print(f"错误: 股票 {stock_code} 在固定估计窗口内的有效交易日少于30个，无法进行模型估计")
                        print(f"  估计窗口: {estimation_start_date} 至 {estimation_end_date}, 有效交易日数: {est_window_length}")
                        continue
                    elif est_window_length < 60:
                        print(f"警告: 股票 {stock_code} 在固定估计窗口内的有效交易日较少 ({est_window_length}个)，建议至少60个")
                else:
                    # 使用相对交易日数量（原有逻辑）
                    # 找到事件开始日期在交易日中的位置
                    future_dates = trading_dates[trading_dates >= event_start_dt]
                    if len(future_dates) == 0:
                        print(f"警告: 股票 {stock_code} 在事件开始日期后无数据")
                        continue
                    event_start_idx = trading_dates.get_loc(future_dates[0])
                    
                    est_start_idx = max(0, event_start_idx - estimation_window)
                    est_end_idx = event_start_idx
                    
                    # 检查估计窗口长度
                    est_window_length = est_end_idx - est_start_idx
                    
                    # 如果估计窗口不足，使用所有可用的历史数据（但至少需要60个交易日）
                    if est_window_length < 60:
                        print(f"警告: 股票 {stock_code} 的历史数据不足，无法提供完整的估计窗口")
                        print(f"  事件开始日期: {event_start_dt.date()}, 可用交易日数: {est_window_length}")
                        print(f"  数据起始日期: {trading_dates[0].date()}")
                        if est_window_length < 30:
                            print(f"  错误: 可用历史数据少于30个交易日，无法进行模型估计")
                            continue
                        # 使用所有可用的历史数据
                        est_start_idx = 0
                        est_window_length = est_end_idx - est_start_idx
                        print(f"  将使用所有可用的历史数据 ({est_window_length}个交易日)")
                    elif est_window_length < estimation_window:
                        print(f"警告: 股票 {stock_code} 的估计窗口不足要求 ({estimation_window}个交易日)，将使用所有可用历史数据 ({est_window_length}个交易日)")
                        est_start_idx = 0
                        est_window_length = est_end_idx - est_start_idx
                    
                    # 获取估计窗口的日期范围
                    est_window_dates = trading_dates[est_start_idx:est_end_idx]
                
                # 筛选该股票在估计窗口内的数据
                stock_data_in_range = merged_data[
                    (merged_data["code"] == stock_code)
                ].copy()
                
                # 将date转换为datetime以便比较
                stock_data_in_range['date_dt'] = pd.to_datetime(stock_data_in_range['date'])
                
                # 筛选在估计窗口内的数据
                estimation_window_data = stock_data_in_range[
                    stock_data_in_range['date_dt'].isin(est_window_dates)
                ].copy()
                
                # 检查有效数据点数量（去除缺失值）
                required_cols = ['excess_returns', 'RiskPremium', 'SMB', 'HML']
                valid_data = estimation_window_data[required_cols].dropna()
                
                # 最小数据要求：如果估计窗口长度>=252，则要求至少60个观测值；否则要求至少30个观测值
                min_required_obs = max(30, min(60, int(est_window_length * 0.9)))
                
                if len(valid_data) < min_required_obs:
                    print(f"警告: 股票 {stock_code} 的估计窗口有效数据不足 (需要至少{min_required_obs}个观测值, 当前{len(valid_data)}个)")
                    print(f"  估计窗口日期范围: {est_window_dates[0].date()} 至 {est_window_dates[-1].date()}")
                    print(f"  该股票在估计窗口内的总数据点: {len(estimation_window_data)}, 有效数据点: {len(valid_data)}")
                    if len(valid_data) < 30:
                        print(f"  错误: 有效数据点少于30个，无法进行模型估计")
                        continue
                    else:
                        print(f"  警告: 数据点略少于理想值，但将继续使用 ({len(valid_data)}个观测值)")
                
                # 准备传递给模型的数据（只包含需要的列）
                estimation_window_data_for_model = estimation_window_data[required_cols + ['code']].dropna()
                
                # 估计模型
                model_params = self.factor_estimator.estimate_model(
                    data=merged_data,
                    stock_code=stock_code,
                    estimation_window_data=estimation_window_data_for_model,
                )
                model_params_dict[stock_code] = model_params
                
                # 计算异常收益率（仅事件窗口期间）
                event_window_data = merged_data[
                    (merged_data["code"] == stock_code)
                    & (pd.to_datetime(merged_data["date"]) >= event_start_dt)
                ].copy()
                
                ar_series = self.factor_estimator.calculate_abnormal_returns(
                    data=event_window_data,
                    stock_code=stock_code,
                    model_params=model_params,
                )
                
                # 创建以日期为索引的Series
                ar_dict[stock_code] = pd.Series(
                    ar_series.values,
                    index=pd.to_datetime(event_window_data["date"]),
                )
                
            except Exception as e:
                print(f"警告: 股票 {stock_code} 处理失败: {e}")
                continue
        
        if not ar_dict:
            raise ValueError("所有股票的处理都失败了，无法继续分析")
        
        # 步骤6: 确定每只股票的事件窗口终点
        print("正在确定事件窗口终点...")
        window_ends = self.window_determiner.determine_all_stock_windows(
            ar_dict=ar_dict,
            event_start_date=event_start_dt,
            initial_window_length=initial_window_length,
            stability_test_window=stability_test_window,
            trading_dates=trading_dates,
        )
        
        # 步骤7: 构建市场基准超额收益率字典
        # 从merged_data中提取RiskPremium，按日期对齐
        market_excess_return_dict = {}
        if 'RiskPremium' in merged_data.columns:
            for _, row in merged_data.iterrows():
                date_val = pd.to_datetime(row['date'])
                if date_val >= event_start_dt:
                    market_excess_return_dict[date_val] = row['RiskPremium']
                    # 也保存date对象作为键，以便匹配
                    market_excess_return_dict[date_val.date()] = row['RiskPremium']
        
        # 步骤8: 计算强度与广度序列
        print("正在计算强度与广度序列...")
        result = self._calculate_intensity_breadth_series(
            ar_dict=ar_dict,
            window_ends=window_ends,
            event_start_date=event_start_dt,
            trading_dates=trading_dates,
            model_params_dict=model_params_dict,
            market_excess_return_dict=market_excess_return_dict if market_excess_return_dict else None,
            sigma_min=sigma_min,
            sigma_min_cross=sigma_min_cross,
            B_min=B_min,
        )
        
        return result
    
    def _validate_inputs(
        self,
        stock_codes: List[str],
        event_start_date: str,
        event_estimated_end_date: str,
        estimation_window: int,
    ):
        """验证输入参数"""
        if not stock_codes:
            raise ValueError("股票代码列表不能为空")
        
        try:
            start_dt = pd.to_datetime(event_start_date)
            end_dt = pd.to_datetime(event_estimated_end_date)
            
            if start_dt >= end_dt:
                raise ValueError("事件开始日期必须早于预估结束日期")
            
            # 检查日期范围（新数据覆盖2015-11-02至2025-10-31）
            if start_dt < pd.to_datetime("2015-11-02") or end_dt > pd.to_datetime("2025-10-31"):
                print("警告: 日期超出数据覆盖范围（2015-11-02至2025-10-31）")
            
        except Exception as e:
            raise ValueError(f"日期格式错误: {e}")
        
        if estimation_window < 60:
            raise ValueError("估计窗口长度应至少为60个交易日")
    
    def _determine_effective_signal_window(
        self,
        window_ends: Dict[str, pd.Timestamp],
        event_start_date: pd.Timestamp,
        trading_dates: pd.DatetimeIndex,
        ar_dict: Dict[str, pd.Series],
        B_min: int = 5,
    ) -> pd.Timestamp:
        """
        确定有效信号窗口终点 T_effective
        
        找到满足 B_t ≥ B_min 的最后一个交易日 t。
        
        Parameters
        ----------
        window_ends : Dict[str, pd.Timestamp]
            每只股票的事件窗口终点
        event_start_date : pd.Timestamp
            事件开始日期
        trading_dates : pd.DatetimeIndex
            所有交易日索引
        ar_dict : Dict[str, pd.Series]
            每只股票的异常收益率序列
        B_min : int, default=5
            最小可行样本数
        
        Returns
        -------
        pd.Timestamp
            有效信号窗口终点 T_effective
        """
        # 找到事件开始日期在交易日中的位置
        if event_start_date not in trading_dates:
            future_dates = trading_dates[trading_dates >= event_start_date]
            if len(future_dates) == 0:
                return event_start_date
            event_start_idx = trading_dates.get_loc(future_dates[0])
        else:
            event_start_idx = trading_dates.get_loc(event_start_date)
        
        # 从事件开始日期往后遍历，找到最后一个满足 B_t ≥ B_min 的日期
        T_effective = event_start_date
        
        # 找到所有有效窗口终点中的最大值，作为搜索范围的上限
        valid_window_ends = {
            code: end_date 
            for code, end_date in window_ends.items() 
            if end_date > event_start_date
        }
        
        if not valid_window_ends:
            return event_start_date
        
        max_end_date = max(valid_window_ends.values())
        search_dates = trading_dates[
            (trading_dates >= event_start_date) & (trading_dates <= max_end_date)
        ]
        
        # 从后往前搜索，找到最后一个满足条件的日期
        for date in reversed(search_dates):
            # 计算该日期的广度 B_t
            active_stocks = [
                code
                for code, end_date in window_ends.items()
                if date <= end_date 
                and end_date > event_start_date
                and code in ar_dict
            ]
            
            breadth = len(active_stocks)
            
            if breadth >= B_min:
                T_effective = date
                break
        
        return T_effective
    
    @staticmethod
    def _calculate_entropy(ar_values: List[float]) -> float:
        """
        计算异常收益率分布的信息熵
        
        Parameters
        ----------
        ar_values : List[float]
            异常收益率的绝对值列表
        
        Returns
        -------
        float
            信息熵值。如果只有一个值或总和为0，返回0。
        """
        if len(ar_values) <= 1:
            return 0.0
        
        total = sum(ar_values)
        if total == 0:
            return 0.0
        
        # 计算每个股票的强度占比
        p_values = [v / total for v in ar_values]
        
        # 计算信息熵：H = -Σ p_i * log(p_i)
        # 使用自然对数
        entropy = 0.0
        for p in p_values:
            if p > 0:  # 避免 log(0)
                entropy -= p * np.log(p)
        
        return entropy
    
    def _calculate_intensity_breadth_series(
        self,
        ar_dict: Dict[str, pd.Series],
        window_ends: Dict[str, pd.Timestamp],
        event_start_date: pd.Timestamp,
        trading_dates: pd.DatetimeIndex,
        model_params_dict: Dict[str, Dict],
        market_excess_return_dict: Optional[Dict[pd.Timestamp, float]] = None,
        sigma_min: float = 0.005,
        sigma_min_cross: float = 0.001,
        B_min: int = 5,
    ) -> pd.DataFrame:
        """
        计算强度与广度序列及所有核函数
        
        Parameters
        ----------
        ar_dict : Dict[str, pd.Series]
            每只股票的异常收益率序列
        window_ends : Dict[str, pd.Timestamp]
            每只股票的事件窗口终点
        event_start_date : pd.Timestamp
            事件开始日期
        trading_dates : pd.DatetimeIndex
            所有交易日索引
        model_params_dict : Dict[str, Dict]
            每只股票的模型参数字典，包含残差标准差
        market_excess_return_dict : Optional[Dict[pd.Timestamp, float]], default=None
            市场基准超额收益率字典，键为日期，值为RiskPremium
        sigma_min : float, default=0.005
            最小噪音水平
        sigma_min_cross : float, default=0.001
            截面最小标准差
        B_min : int, default=5
            有效信号窗口最小样本数
        
        Returns
        -------
        pd.DataFrame
            包含 date, intensity, breadth, kernel_0 到 kernel_5, market_excess_return 列的DataFrame
        """
        # 确定结果日期范围（从事件开始到所有股票中最后一个窗口终点）
        # 排除窗口长度为0的股票（end_date == event_start_date）
        valid_window_ends = {
            code: end_date 
            for code, end_date in window_ends.items() 
            if end_date > event_start_date
        }
        
        if not valid_window_ends:
            # 如果所有股票的窗口长度都为0，返回空结果
            print("警告: 所有股票的事件窗口长度都为0，认为事件对所有股票都没有影响")
            return pd.DataFrame({
                "date": [],
                "intensity": [],
                "breadth": [],
                "kernel_0": [],
                "kernel_1": [],
                "kernel_2": [],
                "kernel_3": [],
                "kernel_4": [],
                "kernel_5": [],
                "market_excess_return": [],
            })
        
        # 确定有效信号窗口
        T_effective = self._determine_effective_signal_window(
            window_ends=window_ends,
            event_start_date=event_start_date,
            trading_dates=trading_dates,
            ar_dict=ar_dict,
            B_min=B_min,
        )
        
        # 仅在有效信号窗口内计算
        result_dates = trading_dates[
            (trading_dates >= event_start_date) & (trading_dates <= T_effective)
        ]
        
        # 提取残差标准差字典
        residual_stds = {
            code: params.get('residual_std', sigma_min)
            for code, params in model_params_dict.items()
        }
        
        # 初始化结果列表
        intensity_list = []
        breadth_list = []
        date_list = []
        kernel_0_list = []
        kernel_1_list = []
        kernel_2_list = []
        kernel_3_list = []
        kernel_4_list = []
        kernel_5_list = []
        market_excess_return_list = []
        
        # 用于kernel_5：保存前一日的AR值字典
        ar_previous_dict = None
        
        for date_idx, date in enumerate(result_dates):
            # 找出当日仍处于事件窗口内的股票
            active_stocks = [
                code
                for code, end_date in window_ends.items()
                if date <= end_date 
                and end_date > event_start_date
                and code in ar_dict
            ]
            
            if not active_stocks:
                continue
            
            # 获取这些股票当日的异常收益率（带符号和绝对值）
            ar_values = []  # 带符号的AR值
            ar_abs_values = []  # 绝对值的AR值
            ar_current_dict = {}  # 当前时刻AR字典（用于kernel_5）
            stock_codes_for_kernels = []  # 对应的股票代码列表
            
            for code in active_stocks:
                ar_series = ar_dict[code]
                # 将date转换为与ar_series索引相同的类型
                ar_series_index = pd.to_datetime(ar_series.index)
                matching_dates = ar_series_index[ar_series_index.date == date.date()]
                if len(matching_dates) > 0:
                    ar_value = ar_series.loc[matching_dates[0]]
                    if not pd.isna(ar_value):
                        ar_values.append(ar_value)
                        ar_abs_values.append(abs(ar_value))
                        ar_current_dict[code] = ar_value
                        stock_codes_for_kernels.append(code)
            
            if not ar_values:
                continue
            
            # 计算强度（平均绝对异常收益率）
            intensity = np.mean(ar_abs_values)
            
            # 计算广度（受影响股票数量）
            breadth = len(ar_values)
            
            # 计算所有核函数
            kernels = ImpactKernels.calculate_all_kernels(
                intensity=intensity,
                breadth=breadth,
                ar_values=ar_values,
                ar_abs_values=ar_abs_values,
                stock_codes=stock_codes_for_kernels,
                residual_stds=residual_stds,
                ar_current_dict=ar_current_dict,
                ar_previous_dict=ar_previous_dict,
                sigma_min=sigma_min,
                sigma_min_cross=sigma_min_cross,
            )
            
            # 获取市场基准超额收益率
            market_excess_return = None
            if market_excess_return_dict is not None:
                # 尝试匹配日期（使用Timestamp或date）
                market_excess_return = market_excess_return_dict.get(date)
                if market_excess_return is None:
                    # 尝试使用date对象匹配
                    market_excess_return = market_excess_return_dict.get(date.date())
            
            # 保存结果
            intensity_list.append(intensity)
            breadth_list.append(breadth)
            date_list.append(date)
            kernel_0_list.append(kernels['kernel_0'])
            kernel_1_list.append(kernels['kernel_1'])
            kernel_2_list.append(kernels['kernel_2'])
            kernel_3_list.append(kernels['kernel_3'])
            kernel_4_list.append(kernels['kernel_4'])
            kernel_5_list.append(kernels['kernel_5'])
            market_excess_return_list.append(market_excess_return if market_excess_return is not None else np.nan)
            
            # 更新前一日AR字典（用于下一次迭代的kernel_5）
            ar_previous_dict = ar_current_dict.copy()
        
        # 构建结果DataFrame
        result = pd.DataFrame({
            "date": date_list,
            "intensity": intensity_list,
            "breadth": breadth_list,
            "kernel_0": kernel_0_list,
            "kernel_1": kernel_1_list,
            "kernel_2": kernel_2_list,
            "kernel_3": kernel_3_list,
            "kernel_4": kernel_4_list,
            "kernel_5": kernel_5_list,
            "market_excess_return": market_excess_return_list,
        })
        
        return result


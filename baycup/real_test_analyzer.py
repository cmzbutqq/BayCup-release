"""实测分析器模块"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from .data_loader import DataLoader
from .event_analyzer import EventAnalyzer
from .early_feature_extractor import EarlyFeatureExtractor
from .classifier_trainer import ClassifierTrainer
from .intensity_predictor import IntensityPredictor
from .volatility_forecaster import VolatilityForecaster
from .portfolio_builder import PortfolioBuilder
from .garch_parameter_loader import GARCHParameterLoader
from .data_preprocessor import DataPreprocessor
from .factor_model import FactorModelEstimator
from .strategy_optimizer import StrategyOptimizer


class RealTestAnalyzer:
    """实测分析器"""
    
    def __init__(
        self,
        stock_data_path: str = "all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv",
        factor_data_path: str = "三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv",
        risk_free_rate_path: str = "无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv",
        events_json_path: str = "test_events.json",
        models_dir: str = "output/third_round/models",
        garch_params_path: str = "documents/GARCH参数.json",
    ):
        """
        初始化实测分析器
        
        所有数据路径参数默认使用新的实测数据，用户通常无需指定任何参数。
        
        Parameters
        ----------
        stock_data_path : str
            股票交易数据文件路径
        factor_data_path : str
            三因子模型数据文件路径
        risk_free_rate_path : str
            无风险利率数据文件路径
        events_json_path : str
            事件JSON文件路径
        models_dir : str
            模型文件目录
        garch_params_path : str
            GARCH参数JSON文件路径
        """
        # 初始化数据加载器（使用实测数据路径）
        self.data_loader = DataLoader(
            stock_data_path=stock_data_path,
            factor_data_path=factor_data_path,
            risk_free_rate_path=risk_free_rate_path,
        )
        
        # 初始化事件分析器
        self.event_analyzer = EventAnalyzer(
            stock_data_path=stock_data_path,
            factor_data_path=factor_data_path,
            risk_free_rate_path=risk_free_rate_path,
        )
        
        # 初始化早期特征提取器
        self.feature_extractor = EarlyFeatureExtractor(data_loader=self.data_loader)
        
        # 初始化数据预处理器和因子模型估计器
        self.preprocessor = DataPreprocessor()
        self.factor_estimator = FactorModelEstimator()
        
        # 初始化投资组合构建器
        self.portfolio_builder = PortfolioBuilder()
        
        # 加载模型
        self.models_dir = Path(models_dir)
        self.events_json_path = Path(events_json_path)
        
        # 加载分类器
        classifier_path = self.models_dir / 'classifier_xgboost.pkl'
        if not classifier_path.exists():
            raise FileNotFoundError(f"分类器模型不存在: {classifier_path}")
        self.classifier = ClassifierTrainer()
        self.classifier.load_model(str(classifier_path))
        print(f"已加载分类器: {classifier_path}")
        
        # 加载强度预测器（可选，仅聚类0需要）
        intensity_predictor_path = self.models_dir / 'intensity_predictor_xgboost.pkl'
        if intensity_predictor_path.exists():
            self.intensity_predictor = IntensityPredictor()
            self.intensity_predictor.load_model(str(intensity_predictor_path))
            print(f"已加载强度预测器: {intensity_predictor_path}")
        else:
            self.intensity_predictor = None
            print(f"警告: 强度预测器不存在: {intensity_predictor_path}，聚类0的预测可能受限")
        
        # 加载GARCH参数
        garch_loader = GARCHParameterLoader(json_path=garch_params_path)
        self.garch_params = garch_loader.load_parameters()
        print(f"已加载GARCH参数: {garch_params_path}")
        
        # 初始化波动率预测器
        self.volatility_forecaster = VolatilityForecaster(garch_params=self.garch_params)
        
        # 初始化策略优化器（使用默认参数：交易成本0.05%，CVaR限制3%）
        self.strategy_optimizer = StrategyOptimizer(
            transaction_cost=0.0005,
            risk_free_rate=0.0,
            cvar_limit=0.03,
            confidence_level=0.95,
        )
    
    def analyze_from_json(
        self,
        events_json_path: str = None,
        force_cluster: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        从JSON文件读取事件并进行分析（最简使用方式）
        
        这是推荐的使用方式，用户无需指定任何参数即可完成实测分析。
        
        Parameters
        ----------
        events_json_path : str, optional
            事件JSON文件路径，默认使用初始化时的路径
        force_cluster : Optional[int], default=None
            强制指定判别类型时判定的簇（0/1/2），默认None表示自动决定
        
        Returns
        -------
        Dict[str, Any]
            包含所有分析结果的字典
        """
        if events_json_path is None:
            events_json_path = self.events_json_path
        else:
            events_json_path = Path(events_json_path)
        
        if not events_json_path.exists():
            raise FileNotFoundError(f"事件JSON文件不存在: {events_json_path}")
        
        # 读取JSON文件
        with open(events_json_path, 'r', encoding='utf-8') as f:
            event_data = json.load(f)
        
        # 解析事件数据格式: [start_date, end_date, [stock_codes], description]
        if not isinstance(event_data, list) or len(event_data) != 4:
            raise ValueError(f"事件JSON格式错误，期望 [start_date, end_date, [stock_codes], description]，实际: {type(event_data)}")
        
        event_start_date = event_data[0]
        event_end_date = event_data[1]
        stock_codes = event_data[2]
        description = event_data[3]
        
        print(f"分析事件: {event_start_date} 至 {event_end_date}")
        print(f"相关股票: {len(stock_codes)} 只")
        print(f"事件描述: {description[:50]}...")
        
        # 调用核心分析方法
        return self.analyze_real_test_event(
            event_start_date=event_start_date,
            event_end_date=event_end_date,
            stock_codes=stock_codes,
            force_cluster=force_cluster,
        )
    
    def analyze_real_test_event(
        self,
        event_start_date: str,
        event_end_date: str,
        stock_codes: List[str],
        estimation_start_date: str = "2024-01-01",
        estimation_end_date: str = "2025-11-09",
        force_cluster: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        分析单个实测事件
        
        Parameters
        ----------
        event_start_date : str
            事件开始日期 (YYYY-MM-DD)
        event_end_date : str
            事件结束日期 (YYYY-MM-DD)
        stock_codes : List[str]
            相关股票代码列表
        estimation_start_date : str, default "2024-01-01"
            模型估计窗口开始日期
        estimation_end_date : str, default "2025-11-09"
            模型估计窗口结束日期（事件开始前一日）
        force_cluster : Optional[int], default=None
            强制指定判别类型时判定的簇（0/1/2），默认None表示自动决定
        
        Returns
        -------
        Dict[str, Any]
            - early_features: 前期特征字典
            - predicted_cluster: 预测的聚类标签
            - predicted_cluster_proba: 预测的聚类概率分布
            - predicted_intensity: 预测的Event_intensity（如适用）
            - volatility_forecast: 波动率预测序列
            - portfolio_returns: 投资组合收益率序列
            - event_result_df: 事件分析结果DataFrame
        """
        print("\n=== 开始实测分析 ===")
        
        # 步骤1: 使用EventAnalyzer计算事件强度和广度（整个事件窗口）
        print("\n步骤1: 计算事件强度和广度...")
        # 使用固定日期范围作为估计窗口（符合实测建模文档要求）
        event_result_df = self.event_analyzer.calculate_event_intensity_breadth(
            stock_codes=stock_codes,
            event_start_date=event_start_date,
            event_estimated_end_date=event_end_date,
            estimation_start_date=estimation_start_date,
            estimation_end_date=estimation_end_date,
            factor_type="circulating",
        )
        
        if event_result_df.empty:
            raise ValueError("事件分析结果为空，请检查数据")
        
        print(f"事件窗口长度: {len(event_result_df)} 个交易日")
        
        # 步骤2-3: 计算异常收益率（11-10至11-12）
        # 注意：EventAnalyzer已经计算了异常收益率，我们只需要提取前期窗口的数据
        print("\n步骤2-3: 提取前期窗口数据（用于特征提取）...")
        
        # 转换日期
        event_start_dt = pd.to_datetime(event_start_date)
        event_end_dt = pd.to_datetime(event_end_date)
        
        # 前期特征提取窗口：事件开始日期至开始日期+2个交易日（前3天）
        # 直接从event_result_df中提取前3行（对应t₀, t₀+1, t₀+2）
        event_result_df['date'] = pd.to_datetime(event_result_df['date'])
        early_window_df = event_result_df.head(3).copy()
        
        if len(early_window_df) < 3:
            raise ValueError(f"前期窗口数据不足3天，实际只有 {len(early_window_df)} 天")
        
        print(f"前期窗口数据: {len(early_window_df)} 个交易日")
        
        # 步骤4: 提取事件前期特征（18个特征，F1-F18）
        print("\n步骤4: 提取前期特征...")
        early_features = self.feature_extractor.extract_early_features(
            event_result_df=early_window_df,
            event_start_date=event_start_date,
            stock_codes=stock_codes,
        )
        
        print(f"成功提取 {len(early_features)} 个特征")
        
        # 步骤5: 使用类别判别模型判断事件类型（聚类0/1/2）
        print("\n步骤5: 预测聚类标签...")
        feature_df = pd.DataFrame([early_features])
        
        # 如果强制指定了簇，则使用指定的簇；否则使用分类器预测
        if force_cluster is not None:
            if force_cluster not in [0, 1, 2]:
                raise ValueError(f"无效的强制聚类标签: {force_cluster}，应为 0, 1 或 2")
            predicted_cluster = force_cluster
            # 仍然计算概率分布用于展示
            predicted_cluster_proba = self.classifier.predict_proba(feature_df)[0]
            print(f"使用强制指定的聚类: {predicted_cluster}")
        else:
            predicted_cluster = int(self.classifier.predict(feature_df)[0])
            predicted_cluster_proba = self.classifier.predict_proba(feature_df)[0]
            
            # 处理无效聚类标签
            if predicted_cluster not in [0, 1, 2]:
                if predicted_cluster == 3:
                    predicted_cluster = 1  # 映射到聚类1
                else:
                    raise ValueError(f"无效的聚类标签: {predicted_cluster}，应为 0, 1 或 2")
            
            print(f"预测聚类: {predicted_cluster}")
        
        print(f"聚类概率: 聚类0={predicted_cluster_proba[0]:.3f}, 聚类1={predicted_cluster_proba[1]:.3f}, 聚类2={predicted_cluster_proba[2]:.3f}")
        
        # 步骤6: 根据类型进行波动率预测
        print("\n步骤6: 预测波动率...")
        
        # 波动率预测窗口：从第4个交易日（t₀+3）开始至结束日期
        # 从event_result_df中获取第4个交易日的日期
        if len(event_result_df) < 4:
            raise ValueError(f"事件窗口数据不足4天，无法进行波动率预测，实际只有 {len(event_result_df)} 天")
        
        forecast_start_dt = pd.to_datetime(event_result_df.iloc[3]['date'])
        
        # 构建投资组合收益率（整个事件窗口，用于波动率预测）
        print("  构建投资组合收益率...")
        portfolio_df = self.portfolio_builder.build_equal_weight_portfolio(
            stock_returns=self._get_stock_returns_for_event(
                stock_codes=stock_codes,
                start_date=event_start_date,
                end_date=event_end_date,
            ),
        )
        
        portfolio_returns = portfolio_df.set_index('date')['portfolio_return']
        portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
        portfolio_returns = portfolio_returns.dropna()
        
        if len(portfolio_returns) < 3:
            raise ValueError(f"投资组合收益率数据不足3天，实际只有 {len(portfolio_returns)} 天")
        
        # 预测Event_intensity（聚类0需要）
        predicted_intensity = None
        if predicted_cluster == 0:
            if self.intensity_predictor is None:
                raise ValueError("聚类0需要强度预测器，但未加载")
            
            print("  预测Event_intensity（聚类0）...")
            intensity_feature_df = pd.DataFrame([{
                f: early_features.get(f) for f in IntensityPredictor.PREDICTION_FEATURES
            }])
            predicted_intensity = float(self.intensity_predictor.predict(intensity_feature_df)[0])
            print(f"  预测的Event_intensity: {predicted_intensity:.6f}")
        
        # 获取初始广度（聚类2需要）
        initial_breadth = None
        if predicted_cluster == 2:
            initial_breadth = float(early_window_df.iloc[0]['breadth']) if 'breadth' in early_window_df.columns else None
            print(f"  初始广度B_E(1): {initial_breadth}")
        
        # 预测波动率序列
        # 注意：forecast_volatility_series方法需要先预测intensity（对于聚类0）
        # 我们需要手动处理这个逻辑
        if predicted_cluster == 0 and predicted_intensity is not None:
            # 对于聚类0，我们需要在forecast_volatility_series中传入预测的intensity
            # 但该方法目前不支持，我们需要手动实现或修改方法
            # 暂时使用一个简化的方法：直接使用预测的intensity值
            volatility_forecast = self._forecast_volatility_with_intensity(
                portfolio_returns=portfolio_returns,
                predicted_intensity=predicted_intensity,
                initial_breadth=initial_breadth,
            )
        else:
            # 对于聚类1和2，直接使用forecast_volatility_series
            volatility_forecast = self.volatility_forecaster.forecast_volatility_series(
                portfolio_returns=portfolio_returns,
                cluster_label=predicted_cluster,
                event_start_date=event_start_date,
                event_result_df=event_result_df,
                intensity_predictor=None,
                initial_breadth=initial_breadth,
            )
        
        # 筛选波动率预测窗口（11-13至11-14）
        volatility_forecast = volatility_forecast[
            (volatility_forecast.index >= forecast_start_dt) &
            (volatility_forecast.index <= event_end_dt)
        ]
        
        print(f"波动率预测序列长度: {len(volatility_forecast)} 个交易日")
        
        # 步骤7-8: 计算投资组合收益率（11-13至11-14）
        print("\n步骤7-8: 计算投资组合收益率...")
        portfolio_returns_forecast = portfolio_returns[
            (portfolio_returns.index >= forecast_start_dt) &
            (portfolio_returns.index <= event_end_dt)
        ]
        
        print(f"投资组合收益率序列长度: {len(portfolio_returns_forecast)} 个交易日")
        
        # 步骤9: 应用策略优化（根据波动率预测调整投资组合权重）
        print("\n步骤9: 应用策略优化...")
        optimized_results = self._apply_strategy_optimization(
            portfolio_returns=portfolio_returns_forecast,
            volatility_forecast=volatility_forecast,
            early_window_returns=portfolio_returns[
                (portfolio_returns.index < forecast_start_dt)
            ],
            predicted_cluster=predicted_cluster,
        )
        
        print(f"策略优化完成:")
        print(f"  优化后累计收益率: {optimized_results['cumulative_return'] * 100:.4f}%")
        print(f"  平均权重: {optimized_results['mean_weight']:.4f}")
        print(f"  交易次数: {optimized_results['num_trades']}")
        print(f"  总交易成本: {optimized_results['total_transaction_cost'] * 100:.4f}%")
        
        # 汇总结果
        result = {
            'early_features': early_features,
            'predicted_cluster': predicted_cluster,
            'predicted_cluster_proba': {
                'cluster_0': float(predicted_cluster_proba[0]),
                'cluster_1': float(predicted_cluster_proba[1]),
                'cluster_2': float(predicted_cluster_proba[2]),
            },
            'predicted_intensity': predicted_intensity,
            'volatility_forecast': volatility_forecast,
            'portfolio_returns': portfolio_returns_forecast,  # 原始等权重收益率
            'optimized_portfolio_returns': optimized_results['optimized_returns'],  # 优化后的收益率
            'optimization_info': optimized_results,  # 优化相关信息
            'event_result_df': event_result_df,
            'event_start_date': event_start_date,
            'event_end_date': event_end_date,
            'stock_codes': stock_codes,
            'initial_breadth': initial_breadth,
        }
        
        print("\n=== 实测分析完成 ===")
        
        return result
    
    def _get_stock_returns_for_event(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """
        获取事件的股票收益率数据
        
        Parameters
        ----------
        stock_codes : List[str]
            股票代码列表
        start_date : str
            开始日期
        end_date : str
            结束日期
        
        Returns
        -------
        pd.DataFrame
            包含 date, code, returns 列的DataFrame
        """
        # 加载股票数据
        stock_data = self.data_loader.load_stock_data(
            stock_codes=stock_codes,
            start_date=start_date,
            end_date=end_date,
        )
        
        # 计算收益率
        stock_data_with_returns = self.preprocessor.calculate_returns(
            stock_data,
            price_col='close'
        )
        
        # 重命名列以匹配PortfolioBuilder的期望格式
        if 'time' in stock_data_with_returns.columns:
            stock_data_with_returns = stock_data_with_returns.rename(columns={'time': 'date'})
        
        return stock_data_with_returns
    
    def _forecast_volatility_with_intensity(
        self,
        portfolio_returns: pd.Series,
        predicted_intensity: float,
        initial_breadth: Optional[float] = None,
    ) -> pd.Series:
        """
        为聚类0预测波动率序列（使用预测的Event_Intensity）
        
        Parameters
        ----------
        portfolio_returns : pd.Series
            组合收益率序列
        predicted_intensity : float
            预测的Event_Intensity值
        initial_breadth : Optional[float]
            初始广度（未使用，但保持接口一致）
        
        Returns
        -------
        pd.Series
            预测的波动率序列（方差）
        """
        cluster_label = 0
        
        # 初始化方差
        variance_t2, epsilon_t2 = self.volatility_forecaster.initialize_variance(
            portfolio_returns=portfolio_returns,
            cluster_label=cluster_label,
        )
        
        # 准备预测序列
        dates = portfolio_returns.index
        variance_series = pd.Series(index=dates, dtype=float)
        
        # 设置初始值（t₀+2日）
        if len(dates) >= 3:
            variance_series.iloc[2] = variance_t2
        
        # 获取GARCH参数
        params = self.garch_params[cluster_label]
        c = params['c']
        phi_1 = params['phi_1']
        
        # 递归预测（从t₀+3开始）
        for i in range(3, len(dates)):
            current_date_idx = i
            prev_date_idx = i - 1
            
            # 获取前一日收益率和当前收益率
            R_prev = self.volatility_forecaster.safe_float(portfolio_returns.iloc[prev_date_idx])
            R_curr = self.volatility_forecaster.safe_float(portfolio_returns.iloc[current_date_idx])
            
            # 计算当前残差
            mu_curr = c + phi_1 * R_prev
            epsilon_curr = R_curr - mu_curr
            
            # 获取前一日方差
            prev_variance = variance_series.iloc[prev_date_idx]
            
            # 使用预测的Event_Intensity作为外部变量
            external_var = predicted_intensity
            
            # 预测下一日方差
            next_variance = self.volatility_forecaster.forecast_variance(
                current_variance=prev_variance,
                current_residual=epsilon_curr,
                cluster_label=cluster_label,
                external_var=external_var,
            )
            
            # 保存预测值
            if current_date_idx < len(variance_series):
                variance_series.iloc[current_date_idx] = next_variance
        
        return variance_series
    
    def _apply_strategy_optimization(
        self,
        portfolio_returns: pd.Series,
        volatility_forecast: pd.Series,
        early_window_returns: pd.Series,
        predicted_cluster: int,
    ) -> Dict[str, Any]:
        """
        应用策略优化（根据波动率预测调整投资组合权重）
        
        Parameters
        ----------
        portfolio_returns : pd.Series
            投资组合收益率序列（预测窗口，索引为日期）
        volatility_forecast : pd.Series
            波动率预测序列（方差，索引为日期）
        early_window_returns : pd.Series
            前期窗口收益率序列（用于计算预期收益率信号）
        predicted_cluster : int
            预测的聚类标签
        
        Returns
        -------
        Dict[str, Any]
            优化结果字典，包含：
            - optimized_returns: 优化后的收益率序列
            - cumulative_return: 累计收益率
            - mean_weight: 平均权重
            - num_trades: 交易次数
            - total_transaction_cost: 总交易成本
            - daily_weights: 每日权重序列
            - daily_cvars: 每日CVaR序列
        """
        if len(portfolio_returns) == 0:
            raise ValueError("投资组合收益率序列为空")
        
        if len(volatility_forecast) == 0:
            raise ValueError("波动率预测序列为空")
        
        # 确保两个序列的索引对齐
        common_dates = portfolio_returns.index.intersection(volatility_forecast.index)
        if len(common_dates) == 0:
            raise ValueError("投资组合收益率和波动率预测的日期不匹配")
        
        portfolio_returns = portfolio_returns.loc[common_dates]
        volatility_forecast = volatility_forecast.loc[common_dates]
        
        # 计算预期收益率信号（基于前3天的平均异常收益）
        # 使用前期窗口的收益率（如果有的话）或前3天的收益率
        if len(early_window_returns) >= 3:
            early_returns = early_window_returns.tail(3).values
        elif len(portfolio_returns) >= 3:
            # 如果没有前期窗口数据，使用预测窗口的前3天
            early_returns = portfolio_returns.head(3).values
        else:
            # 如果数据不足，使用0作为预期收益率
            early_returns = np.array([0.0])
        
        expected_return = self.strategy_optimizer.compute_directional_signal(
            early_returns=np.array(early_returns),
            signal_strength=0.005,
        )
        
        # 初始化状态
        current_weight = 1.0  # 初始权重为1.0（满仓）
        initial_capital = 1.0
        capital = initial_capital
        optimized_returns = pd.Series(index=portfolio_returns.index, dtype=float)
        daily_weights = pd.Series(index=portfolio_returns.index, dtype=float)
        daily_cvars = pd.Series(index=portfolio_returns.index, dtype=float)
        num_trades = 0
        total_transaction_cost = 0.0
        
        # 对每一天进行优化
        dates = portfolio_returns.index
        for i, date in enumerate(dates):
            # 获取当日的真实收益率
            R_curr = float(portfolio_returns.loc[date])
            
            # 使用当日的波动率预测作为方差来优化当日权重
            # 在实测场景中，我们可以使用当日的波动率预测（这是对当日风险的预测）
            # 这样不同聚类的波动率预测差异会体现在权重优化结果中
            if date in volatility_forecast.index:
                variance = float(volatility_forecast.loc[date])
            elif i > 0:
                # 如果当日没有，使用前一日
                prev_date = dates[i-1]
                if prev_date in volatility_forecast.index:
                    variance = float(volatility_forecast.loc[prev_date])
                else:
                    variance = float(volatility_forecast.mean())
            else:
                # 第一天且当日没有，使用平均值
                variance = float(volatility_forecast.mean())
            
            # 优化权重（使用当日的波动率预测）
            optimal_weight, opt_info = self.strategy_optimizer.optimize_portfolio(
                expected_return=expected_return,
                variance=variance,
                current_weight=current_weight,
            )
            
            # 计算交易成本
            weight_change = abs(optimal_weight - current_weight)
            if weight_change > 1e-6:
                # 有交易
                trade_cost = self.strategy_optimizer.transaction_cost * weight_change * capital
                capital -= trade_cost
                total_transaction_cost += trade_cost
                num_trades += 1
            
            # 更新权重
            current_weight = optimal_weight
            
            # 计算当日收益（真实收益率 * 权重）
            daily_return = R_curr * current_weight
            capital *= (1 + daily_return)
            
            # 记录
            optimized_returns.loc[date] = daily_return
            daily_weights.loc[date] = current_weight
            daily_cvars.loc[date] = opt_info.get('cvar', 0.0)
        
        # 计算累计收益率
        cumulative_return = (capital / initial_capital) - 1.0
        mean_weight = float(daily_weights.mean())
        
        return {
            'optimized_returns': optimized_returns,
            'cumulative_return': float(cumulative_return),
            'mean_weight': mean_weight,
            'num_trades': num_trades,
            'total_transaction_cost': float(total_transaction_cost),
            'daily_weights': daily_weights,
            'daily_cvars': daily_cvars,
            'final_capital': float(capital),
        }


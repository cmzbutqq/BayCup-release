"""回测系统模块"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import json

from .backtest_visualizer import BacktestVisualizer
from .backtest_analyzer import BacktestAnalyzer
from .backtest_report_generator import BacktestReportGenerator


class Backtester:
    """回测系统"""
    
    @staticmethod
    def safe_float(value):
        """
        安全地将值转换为float
        
        处理各种可能的类型，包括列表、数组、标量等
        
        Parameters
        ----------
        value : Any
            待转换的值
            
        Returns
        -------
        float
            转换后的浮点数
            
        Raises
        ------
        ValueError
            如果无法转换为float
        """
        if isinstance(value, (list, np.ndarray)):
            if len(value) > 0:
                first_elem = value[0] if isinstance(value, list) else value.flat[0]
                if isinstance(first_elem, (int, float, np.number)):
                    return float(first_elem)
                else:
                    raise ValueError(f"无法从列表/数组的第一个元素 {first_elem} (type: {type(first_elem)}) 转换为float")
            else:
                raise ValueError("无法从空列表/数组转换为float")
        elif isinstance(value, (int, float, np.number)):
            return float(value)
        else:
            try:
                return float(value)
            except (ValueError, TypeError) as e:
                raise ValueError(f"无法将值 {value} (type: {type(value)}) 转换为float: {e}")
    
    def __init__(
        self,
        classifier=None,
        intensity_predictor=None,
        volatility_forecaster=None,
        strategy_optimizer=None,
        garch_params: Optional[Dict] = None,
        transaction_cost: float = 0.0005,
        stop_loss_threshold: float = -0.08,
        initial_capital: float = 1.0,
        return_predictor=None,
        use_predicted_return: bool = False,
    ):
        """
        初始化回测系统
        
        Parameters
        ----------
        classifier
            分类器模型
        intensity_predictor
            Event_Intensity预测器
        volatility_forecaster
            波动率预测器
        strategy_optimizer
            策略优化器
        garch_params : Optional[Dict]
            GARCH参数字典
        transaction_cost : float, default=0.0005
            交易成本
        stop_loss_threshold : float, default=-0.08
            止损阈值（-8%）
        initial_capital : float, default=1.0
            初始资金
        return_predictor
            收益预测模型（ReturnPredictor实例），用于新策略
        use_predicted_return : bool, default=False
            是否使用预测收益率方法（新策略）
            False: 使用原策略（compute_directional_signal）
            True: 使用新策略（compute_predicted_return_signal）
        """
        self.classifier = classifier
        self.intensity_predictor = intensity_predictor
        self.volatility_forecaster = volatility_forecaster
        self.strategy_optimizer = strategy_optimizer
        self.garch_params = garch_params
        self.transaction_cost = transaction_cost
        self.stop_loss_threshold = stop_loss_threshold
        self.initial_capital = initial_capital
        self.return_predictor = return_predictor
        self.use_predicted_return = use_predicted_return
    
    def backtest_event(
        self,
        event_result_df: pd.DataFrame,
        portfolio_returns: pd.Series,
        early_features: Dict[str, float],
        event_start_date: str,
        stock_codes: Optional[List[str]] = None,
        initial_breadth: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        回测单个事件
        
        Parameters
        ----------
        event_result_df : pd.DataFrame
            事件分析结果DataFrame
        portfolio_returns : pd.Series
            组合收益率序列
        early_features : Dict[str, float]
            早期特征（18个特征）
        event_start_date : str
            事件开始日期
        stock_codes : Optional[List[str]]
            股票代码列表
        initial_breadth : Optional[float]
            初始广度B_E(1)（簇2需要）
        
        Returns
        -------
        Dict[str, Any]
            回测结果字典
        """
        # 1. 预测聚类标签（t₀+2收盘后）
        if self.classifier is None:
            raise ValueError("分类器未设置")
        
        feature_df = pd.DataFrame([early_features])
        predicted_cluster = int(self.classifier.predict(feature_df)[0])
        
        # 处理聚类标签3（如果存在，映射到最近的聚类或跳过）
        if predicted_cluster not in [0, 1, 2]:
            if predicted_cluster == 3:
                # 聚类3可能对应某个现有聚类，暂时映射到簇1
                predicted_cluster = 1
            else:
                raise ValueError(f"无效的聚类标签: {predicted_cluster}，应为 0, 1 或 2")
        
        # 2. 初始化波动率（t₀+2日）
        if self.volatility_forecaster is None:
            raise ValueError("波动率预测器未设置")
        
        # 确保portfolio_returns是Series类型，并且所有值都是标量
        if not isinstance(portfolio_returns, pd.Series):
            if isinstance(portfolio_returns, (list, np.ndarray)):
                # 如果没有索引，使用event_result_df的日期
                if 'date' in event_result_df.columns:
                    dates = pd.to_datetime(event_result_df['date'])
                    portfolio_returns = pd.Series(portfolio_returns, index=dates)
                else:
                    portfolio_returns = pd.Series(portfolio_returns)
            else:
                raise ValueError(f"portfolio_returns类型错误: {type(portfolio_returns)}")
        
        # 验证并清理portfolio_returns中的所有值，确保都是标量float
        cleaned_values = []
        cleaned_indices = []
        for idx in range(len(portfolio_returns)):
            try:
                val = self.safe_float(portfolio_returns.iloc[idx])
                cleaned_values.append(val)
                cleaned_indices.append(portfolio_returns.index[idx])
            except ValueError as e:
                # 跳过无法转换的值
                continue
        
        if len(cleaned_values) < len(portfolio_returns):
            print(f"警告: portfolio_returns中有 {len(portfolio_returns) - len(cleaned_values)} 个值无法转换为float，已跳过")
        
        if len(cleaned_values) < 3:
            raise ValueError(f"清理后的portfolio_returns不足3个有效值（需要至少3天），实际只有{len(cleaned_values)}个")
        
        portfolio_returns = pd.Series(cleaned_values, index=cleaned_indices)
        
        initial_variance, initial_residual = self.volatility_forecaster.initialize_variance(
            portfolio_returns=portfolio_returns,
            cluster_label=predicted_cluster,
        )
        
        # 3. 预测Event_Intensity（簇0）
        predicted_intensity = None
        if predicted_cluster == 0 and self.intensity_predictor is not None:
            # 强度预测器只需要10个特定特征
            from .intensity_predictor import IntensityPredictor
            intensity_features = {f: early_features.get(f) for f in IntensityPredictor.PREDICTION_FEATURES}
            intensity_feature_df = pd.DataFrame([intensity_features])
            predicted_intensity = self.intensity_predictor.predict(intensity_feature_df)[0]
        
        # 4. 计算预期收益率信号
        if self.strategy_optimizer is None:
            raise ValueError("策略优化器未设置")
        
        if self.use_predicted_return:
            # 使用新策略：基于收益预测模型
            if self.return_predictor is None:
                raise ValueError("使用预测收益率策略需要设置 return_predictor")
            
            expected_return = self.strategy_optimizer.compute_predicted_return_signal(
                early_features=early_features,
                return_predictor=self.return_predictor,
                predicted_cluster=predicted_cluster,
            )
        else:
            # 使用原策略：基于前3天平均异常收益的符号判断
            # 确保有足够的数据
            if len(portfolio_returns) < 3:
                raise ValueError(f"组合收益率序列不足3天，实际只有{len(portfolio_returns)}天")
            
            # 安全地提取前3天的收益率
            early_returns_list = []
            for idx in range(min(3, len(portfolio_returns))):
                try:
                    val = self.safe_float(portfolio_returns.iloc[idx])
                    early_returns_list.append(val)
                except ValueError as e:
                    raise ValueError(f"无法提取前3天收益率（索引 {idx}）: {e}")
            
            early_returns = np.array(early_returns_list)
            expected_return = self.strategy_optimizer.compute_directional_signal(early_returns)
        
        # 5. 初始化回测状态
        capital = self.initial_capital
        current_weight = 0.0  # 前3天不交易
        positions = []
        trades = []
        daily_returns = []
        daily_variances = []
        daily_cvars = []
        
        # 6. 从t₀+3开始交易
        dates = portfolio_returns.index
        t0_idx = 0
        
        for i in range(3, len(dates)):
            # 检查止损
            if capital < self.initial_capital * (1 + self.stop_loss_threshold):
                # 触发止损，清仓
                if current_weight > 0:
                    trades.append({
                        'date': dates[i],
                        'action': 'stop_loss',
                        'weight': 0.0,
                        'capital': capital,
                    })
                break
            
            # 获取当前收益率和残差（使用安全转换）
            try:
                R_prev_raw = portfolio_returns.iloc[i-1]
                R_curr_raw = portfolio_returns.iloc[i]
                
                # 详细检查原始值
                if isinstance(R_prev_raw, (list, tuple, np.ndarray)):
                    raise ValueError(f"R_prev_raw是列表/数组类型: {type(R_prev_raw)} = {R_prev_raw}")
                if isinstance(R_curr_raw, (list, tuple, np.ndarray)):
                    raise ValueError(f"R_curr_raw是列表/数组类型: {type(R_curr_raw)} = {R_curr_raw}")
                
                R_prev = self.safe_float(R_prev_raw)
                R_curr = self.safe_float(R_curr_raw)
            except ValueError as e:
                raise ValueError(f"事件回测失败（日期索引 {i}）: {e}, R_prev_raw type: {type(R_prev_raw)}, R_curr_raw value: {repr(R_prev_raw)}, R_curr_raw type: {type(R_curr_raw)}, R_curr_raw value: {repr(R_curr_raw)}")
            
            # 验证转换后的值确实是float
            if not isinstance(R_prev, (int, float)):
                raise ValueError(f"R_prev转换后不是float类型: {type(R_prev)} = {R_prev}")
            if not isinstance(R_curr, (int, float)):
                raise ValueError(f"R_curr转换后不是float类型: {type(R_curr)} = {R_curr}")
            
            # 计算残差
            if self.garch_params and predicted_cluster in self.garch_params:
                params = self.garch_params[predicted_cluster]
                c = params['c']
                phi_1 = params['phi_1']
                # 确保参数也是float
                if not isinstance(c, (int, float)) or not isinstance(phi_1, (int, float)):
                    raise ValueError(f"GARCH参数类型错误: c={type(c)}, phi_1={type(phi_1)}")
                mu_curr = c + phi_1 * R_prev
                
                # 验证mu_curr是float
                if not isinstance(mu_curr, (int, float)):
                    raise ValueError(f"mu_curr计算后不是float类型: {type(mu_curr)} = {mu_curr}, c={c}, phi_1={phi_1}, R_prev={R_prev}")
                
                # 验证R_curr和mu_curr都是标量
                if isinstance(R_curr, (list, tuple, np.ndarray)):
                    raise ValueError(f"R_curr是列表/数组类型，无法进行减法运算: {type(R_curr)} = {R_curr}")
                if isinstance(mu_curr, (list, tuple, np.ndarray)):
                    raise ValueError(f"mu_curr是列表/数组类型，无法进行减法运算: {type(mu_curr)} = {mu_curr}")
                
                epsilon_curr = R_curr - mu_curr
            else:
                epsilon_curr = R_curr
            
            # 获取前一日方差
            if i == 3:
                prev_variance = initial_variance
            else:
                prev_variance = daily_variances[-1] if daily_variances else initial_variance
            
            # 计算外部变量
            external_var = None
            if predicted_cluster == 0:
                external_var = predicted_intensity
            elif predicted_cluster == 2 and initial_breadth is not None:
                external_var = self.volatility_forecaster.compute_interaction_4(
                    initial_breadth=initial_breadth,
                    current_date_index=i,
                    event_start_index=t0_idx,
                )
            
            # 预测下一日方差
            next_variance = self.volatility_forecaster.forecast_variance(
                current_variance=prev_variance,
                current_residual=epsilon_curr,
                cluster_label=predicted_cluster,
                external_var=external_var,
            )
            
            # 优化权重
            optimal_weight, opt_info = self.strategy_optimizer.optimize_portfolio(
                expected_return=expected_return,
                variance=next_variance,
                current_weight=current_weight,
            )
            
            # 执行交易
            weight_change = abs(optimal_weight - current_weight)
            if weight_change > 1e-6:
                # 有交易
                trade_cost = self.transaction_cost * weight_change * capital
                capital -= trade_cost
                trades.append({
                    'date': dates[i],
                    'action': 'trade',
                    'weight': optimal_weight,
                    'weight_change': weight_change,
                    'trade_cost': trade_cost,
                    'capital': capital,
                })
            
            # 更新持仓
            current_weight = optimal_weight
            
            # 计算当日收益
            daily_return = R_curr * current_weight
            capital *= (1 + daily_return)
            
            # 记录
            positions.append({
                'date': dates[i],
                'weight': current_weight,
                'capital': capital,
                'return': daily_return,
                'variance': next_variance,
                'cvar': opt_info.get('cvar', 0.0),
            })
            
            daily_returns.append(daily_return)
            daily_variances.append(next_variance)
            daily_cvars.append(opt_info.get('cvar', 0.0))
        
        # 计算回测指标
        if len(daily_returns) > 0:
            total_return = (capital / self.initial_capital) - 1.0
            cumulative_returns = np.cumprod(1 + np.array(daily_returns)) - 1.0
            max_drawdown = self._calculate_max_drawdown(cumulative_returns)
            sharpe_ratio = self._calculate_sharpe_ratio(daily_returns)
            win_rate = sum(1 for r in daily_returns if r > 0) / len(daily_returns) if daily_returns else 0.0
        else:
            total_return = 0.0
            max_drawdown = 0.0
            sharpe_ratio = 0.0
            win_rate = 0.0
        
        result = {
            'event_start_date': event_start_date,
            'predicted_cluster': int(predicted_cluster),
            'total_return': float(total_return),
            'final_capital': float(capital),
            'max_drawdown': float(max_drawdown),
            'sharpe_ratio': float(sharpe_ratio),
            'win_rate': float(win_rate),
            'num_trades': len(trades),
            'total_transaction_cost': sum(t.get('trade_cost', 0) for t in trades),
            'positions': positions,
            'trades': trades,
        }
        
        return result
    
    def _calculate_max_drawdown(self, cumulative_returns) -> float:
        """计算最大回撤"""
        # 确保cumulative_returns是numpy数组
        if not isinstance(cumulative_returns, np.ndarray):
            cumulative_returns = np.array(cumulative_returns)
        
        # 清理cumulative_returns，确保所有值都是标量
        cleaned_returns = []
        for r in cumulative_returns:
            try:
                val = self.safe_float(r)
                cleaned_returns.append(val)
            except ValueError:
                continue
        
        if len(cleaned_returns) == 0:
            return 0.0
        
        cumulative_returns = np.array(cleaned_returns)
        
        if len(cumulative_returns) == 0:
            return 0.0
        
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = cumulative_returns - running_max
        return float(np.min(drawdown))
    
    def _calculate_sharpe_ratio(self, returns, risk_free_rate: float = 0.0) -> float:
        """计算夏普比率"""
        # 确保returns是numpy数组
        if not isinstance(returns, np.ndarray):
            returns = np.array(returns)
        
        # 清理returns，确保所有值都是标量
        cleaned_returns = []
        for r in returns:
            try:
                val = self.safe_float(r)
                cleaned_returns.append(val)
            except ValueError:
                continue
        
        if len(cleaned_returns) == 0:
            return 0.0
        
        returns = np.array(cleaned_returns)
        
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        
        excess_returns = returns - risk_free_rate
        return float(np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252))  # 年化
    
    def backtest_multiple_events(
        self,
        events_list: List[Dict[str, Any]],
        output_dir: Optional[str] = "output/backtest",
    ) -> pd.DataFrame:
        """
        回测多个事件
        
        Parameters
        ----------
        events_list : List[Dict[str, Any]]
            事件列表，每个事件包含：
            - event_result_df: 事件分析结果DataFrame
            - portfolio_returns: 组合收益率序列
            - early_features: 早期特征
            - event_start_date: 事件开始日期
            - stock_codes: 股票代码列表（可选）
            - initial_breadth: 初始广度（可选）
        output_dir : str
            输出目录
        
        Returns
        -------
        pd.DataFrame
            回测结果汇总DataFrame
        """
        results = []
        
        for i, event_data in enumerate(events_list):
            print(f"回测事件 {i+1}/{len(events_list)}...")
            try:
                result = self.backtest_event(**event_data)
                results.append(result)
            except Exception as e:
                import traceback
                error_msg = str(e)
                # 如果是类型错误，提供更详细的信息
                if "unsupported operand type" in error_msg or "list" in error_msg.lower():
                    print(f"警告: 事件 {i+1} 回测失败: {error_msg}")
                    # 打印堆栈跟踪的前几行
                    tb_lines = traceback.format_exc().split('\n')
                    for line in tb_lines[:10]:  # 只打印前10行
                        if line.strip():
                            print(f"  {line}")
                else:
                    print(f"警告: 事件 {i+1} 回测失败: {error_msg}")
                continue
        
        # 汇总结果
        summary_df = pd.DataFrame([
            {
                'event_start_date': r['event_start_date'],
                'predicted_cluster': r['predicted_cluster'],
                'total_return': r['total_return'],
                'max_drawdown': r['max_drawdown'],
                'sharpe_ratio': r['sharpe_ratio'],
                'win_rate': r['win_rate'],
                'num_trades': r['num_trades'],
                'total_transaction_cost': r['total_transaction_cost'],
            }
            for r in results
        ])
        
        # 保存结果（如果指定了输出目录）
        if output_dir is not None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            summary_df.to_csv(output_path / 'backtest_summary.csv', index=False, encoding='utf-8-sig')
            
            # 保存详细结果
            with open(output_path / 'backtest_details.json', 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2, default=str)
            
            print(f"回测结果已保存至: {output_path}")
            
            # 生成可视化和分析
            if len(results) > 0 and len(summary_df) > 0:
                print("\n生成回测结果可视化和分析...")
                
                # 创建图表目录
                plots_dir = output_path / 'plots'
                plots_dir.mkdir(parents=True, exist_ok=True)
                
                # 生成可视化图表
                visualizer = BacktestVisualizer()
                
                try:
                    visualizer.plot_cumulative_returns(
                        results=results,
                        output_path=str(plots_dir / 'cumulative_returns.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成累计收益曲线失败: {e}")
                
                try:
                    visualizer.plot_drawdown(
                        results=results,
                        output_path=str(plots_dir / 'drawdown.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成回撤曲线失败: {e}")
                
                try:
                    visualizer.plot_position_weights(
                        results=results,
                        output_path=str(plots_dir / 'position_weights.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成持仓权重变化图失败: {e}")
                
                try:
                    visualizer.plot_return_distribution(
                        summary_df=summary_df,
                        output_path=str(plots_dir / 'return_distribution.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成收益分布图失败: {e}")
                
                try:
                    visualizer.plot_cluster_comparison(
                        summary_df=summary_df,
                        output_path=str(plots_dir / 'cluster_comparison.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成聚类对比图失败: {e}")
                
                try:
                    visualizer.plot_temporal_analysis(
                        summary_df=summary_df,
                        output_path=str(plots_dir / 'temporal_analysis.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成时间序列分析图失败: {e}")
                
                try:
                    visualizer.plot_trade_analysis(
                        results=results,
                        output_path=str(plots_dir / 'trade_analysis.png'),
                    )
                except Exception as e:
                    print(f"警告: 生成交易行为分析图失败: {e}")
                
                # 生成统计分析
                analyzer = BacktestAnalyzer()
                
                try:
                    analysis = analyzer.generate_comprehensive_analysis(
                        summary_df=summary_df,
                        results=results,
                    )
                    
                    # 保存分析结果
                    with open(output_path / 'backtest_analysis.json', 'w', encoding='utf-8') as f:
                        json.dump(analysis, f, ensure_ascii=False, indent=2, default=str)
                    
                    print(f"统计分析结果已保存至: {output_path / 'backtest_analysis.json'}")
                    
                    # 生成HTML报告
                    try:
                        report_generator = BacktestReportGenerator()
                        html_file = report_generator.generate_html_report(
                            output_dir=str(output_path),
                            summary_df=summary_df,
                            analysis=analysis,
                        )
                        print(f"HTML报告已生成: {html_file}")
                    except Exception as e:
                        print(f"警告: 生成HTML报告失败: {e}")
                        import traceback
                        traceback.print_exc()
                except Exception as e:
                    print(f"警告: 生成统计分析失败: {e}")
                    import traceback
                    traceback.print_exc()
        
        return summary_df


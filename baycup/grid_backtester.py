"""网格化回测模块"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import json
from itertools import product

from .backtester import Backtester
from .strategy_optimizer import StrategyOptimizer
from .volatility_forecaster import VolatilityForecaster
from .garch_parameter_loader import GARCHParameterLoader
from .classifier_trainer import ClassifierTrainer
from .intensity_predictor import IntensityPredictor


class GridBacktester:
    """网格化回测器"""
    
    def __init__(
        self,
        classifier=None,
        intensity_predictor=None,
        volatility_forecaster=None,
        garch_params: Optional[Dict] = None,
    ):
        """
        初始化网格化回测器
        
        Parameters
        ----------
        classifier
            分类器模型
        intensity_predictor
            Event_Intensity预测器
        volatility_forecaster
            波动率预测器
        garch_params : Optional[Dict]
            GARCH参数字典
        """
        self.classifier = classifier
        self.intensity_predictor = intensity_predictor
        self.volatility_forecaster = volatility_forecaster
        self.garch_params = garch_params
    
    @staticmethod
    def generate_parameter_grid() -> List[Dict[str, float]]:
        """
        生成参数网格
        
        Returns
        -------
        List[Dict[str, float]]
            参数组合列表，每个字典包含：
            - L_max: 最大止损比例（负值，如-0.05表示-5%）
            - transaction_cost: 交易成本（如0.0005表示0.05%）
        """
        # L_max: [5%, 3%, 2%, 1.5%] → [-0.05, -0.03, -0.02, -0.015]
        L_max_values = [-0.05, -0.03, -0.02, -0.015]
        
        # 交易成本 c: [0.05%, 0.1%, 0.2%] → [0.0005, 0.001, 0.002]
        transaction_cost_values = [0.0005, 0.001, 0.002]
        
        # 生成所有组合
        parameter_grid = []
        for L_max, transaction_cost in product(L_max_values, transaction_cost_values):
            parameter_grid.append({
                'L_max': L_max,
                'transaction_cost': transaction_cost,
            })
        
        return parameter_grid
    
    def run_grid_backtest(
        self,
        events_list: List[Dict[str, Any]],
        parameter_grid: Optional[List[Dict[str, float]]] = None,
        initial_capital: float = 1.0,
    ) -> pd.DataFrame:
        """
        执行网格化回测
        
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
        parameter_grid : Optional[List[Dict[str, float]]]
            参数网格，如果为None则使用默认网格
        initial_capital : float, default=1.0
            初始资金
        
        Returns
        -------
        pd.DataFrame
            网格化回测结果汇总，包含：
            - L_max: 最大止损比例
            - transaction_cost: 交易成本
            - total_events: 总事件数
            - avg_return: 平均收益率
            - total_return: 总收益率
            - avg_sharpe_ratio: 平均夏普比率
            - avg_max_drawdown: 平均最大回撤
            - avg_win_rate: 平均胜率
            - total_trades: 总交易次数
            - total_transaction_cost: 总交易成本
        """
        if parameter_grid is None:
            parameter_grid = self.generate_parameter_grid()
        
        print(f"开始网格化回测，共 {len(parameter_grid)} 种参数组合...")
        
        grid_results = []
        
        for idx, params in enumerate(parameter_grid, 1):
            L_max = params['L_max']
            transaction_cost = params['transaction_cost']
            
            print(f"\n[{idx}/{len(parameter_grid)}] 参数组合: L_max={L_max:.1%}, 交易成本={transaction_cost:.3%}")
            
            # 创建策略优化器（使用当前参数）
            strategy_optimizer = StrategyOptimizer(
                transaction_cost=transaction_cost,
                cvar_limit=abs(L_max),  # CVaR限制等于L_max的绝对值
            )
            
            # 创建回测器（使用当前参数）
            backtester = Backtester(
                classifier=self.classifier,
                intensity_predictor=self.intensity_predictor,
                volatility_forecaster=self.volatility_forecaster,
                strategy_optimizer=strategy_optimizer,
                garch_params=self.garch_params,
                transaction_cost=transaction_cost,
                stop_loss_threshold=L_max,
                initial_capital=initial_capital,
            )
            
            # 执行回测
            try:
                summary_df = backtester.backtest_multiple_events(
                    events_list=events_list,
                    output_dir=None,  # 不保存中间结果
                )
                
                if len(summary_df) > 0:
                    # 计算汇总指标
                    grid_result = {
                        'L_max': L_max,
                        'transaction_cost': transaction_cost,
                        'total_events': len(summary_df),
                        'avg_return': float(summary_df['total_return'].mean()),
                        'total_return': float(summary_df['total_return'].sum()),
                        'avg_sharpe_ratio': float(summary_df['sharpe_ratio'].mean()),
                        'avg_max_drawdown': float(summary_df['max_drawdown'].mean()),
                        'avg_win_rate': float(summary_df['win_rate'].mean()),
                        'total_trades': int(summary_df['num_trades'].sum()),
                        'total_transaction_cost': float(summary_df['total_transaction_cost'].sum()),
                    }
                    grid_results.append(grid_result)
                    
                    print(f"  结果: 平均收益率={grid_result['avg_return']:.4f}, "
                          f"平均夏普比率={grid_result['avg_sharpe_ratio']:.4f}, "
                          f"平均最大回撤={grid_result['avg_max_drawdown']:.4f}")
                else:
                    print(f"  警告: 没有有效的回测结果")
            except Exception as e:
                print(f"  错误: 回测失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 转换为DataFrame
        if grid_results:
            grid_df = pd.DataFrame(grid_results)
            # 按平均收益率降序排序
            grid_df = grid_df.sort_values('avg_return', ascending=False)
            return grid_df
        else:
            return pd.DataFrame()
    
    def save_grid_results(
        self,
        grid_df: pd.DataFrame,
        output_dir: str,
        dataset_name: str = "dataset",
    ):
        """
        保存网格化回测结果
        
        Parameters
        ----------
        grid_df : pd.DataFrame
            网格化回测结果DataFrame
        output_dir : str
            输出目录
        dataset_name : str, default="dataset"
            数据集名称（用于文件命名）
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存CSV
        csv_path = output_path / f'grid_results_{dataset_name}.csv'
        grid_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"网格化回测结果已保存至: {csv_path}")
        
        # 保存JSON
        json_path = output_path / f'grid_results_{dataset_name}.json'
        grid_results_dict = grid_df.to_dict('records')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(grid_results_dict, f, ensure_ascii=False, indent=2, default=str)
        print(f"详细结果已保存至: {json_path}")
        
        # 打印最佳参数组合
        if len(grid_df) > 0:
            best_params = grid_df.iloc[0]
            print(f"\n最佳参数组合（按平均收益率）:")
            print(f"  L_max: {best_params['L_max']:.1%}")
            print(f"  交易成本: {best_params['transaction_cost']:.3%}")
            print(f"  平均收益率: {best_params['avg_return']:.4f}")
            print(f"  平均夏普比率: {best_params['avg_sharpe_ratio']:.4f}")


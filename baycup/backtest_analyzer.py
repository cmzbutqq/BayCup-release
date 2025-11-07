"""回测结果分析模块"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from scipy import stats


class BacktestAnalyzer:
    """回测结果分析器"""
    
    @staticmethod
    def analyze_by_cluster(summary_df: pd.DataFrame) -> Dict[str, Any]:
        """
        按聚类分组的统计分析
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
            
        Returns
        -------
        Dict[str, Any]
            按聚类分组的统计结果
        """
        if summary_df.empty or 'predicted_cluster' not in summary_df.columns:
            return {}
        
        cluster_stats = {}
        clusters = sorted(summary_df['predicted_cluster'].unique())
        
        for cluster in clusters:
            cluster_data = summary_df[summary_df['predicted_cluster'] == cluster]
            
            # 基于num_trades > 0判断活跃事件（有交易的事件）
            active_events = cluster_data[cluster_data['num_trades'] > 0]
            inactive_events = cluster_data[cluster_data['num_trades'] == 0]
            
            # 活跃事件的收益统计
            active_returns = active_events['total_return'] if len(active_events) > 0 else pd.Series(dtype=float)
            
            stats_dict = {
                'event_count': len(cluster_data),
                'active_event_count': len(active_events),
                'inactive_event_count': len(inactive_events),
                'avg_return': float(active_returns.mean()) if len(active_returns) > 0 else 0.0,
                'std_return': float(active_returns.std()) if len(active_returns) > 0 else 0.0,
                'median_return': float(active_returns.median()) if len(active_returns) > 0 else 0.0,
                'min_return': float(active_returns.min()) if len(active_returns) > 0 else 0.0,
                'max_return': float(active_returns.max()) if len(active_returns) > 0 else 0.0,
                # 只对有交易的事件计算平均指标
                'avg_sharpe_ratio': float(active_events['sharpe_ratio'].mean()) if len(active_events) > 0 else 0.0,
                'avg_win_rate': float(active_events['win_rate'].mean()) if len(active_events) > 0 else 0.0,
                'avg_max_drawdown': float(active_events['max_drawdown'].mean()) if len(active_events) > 0 else 0.0,
                'avg_num_trades': float(cluster_data['num_trades'].mean()),
                'total_trades': int(cluster_data['num_trades'].sum()),
                'avg_transaction_cost': float(cluster_data['total_transaction_cost'].mean()),
                'total_transaction_cost': float(cluster_data['total_transaction_cost'].sum()),
            }
            
            cluster_stats[f'cluster_{cluster}'] = stats_dict
        
        return cluster_stats
    
    @staticmethod
    def analyze_by_time(summary_df: pd.DataFrame) -> Dict[str, Any]:
        """
        按时间维度的统计分析（年份、月份）
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
            
        Returns
        -------
        Dict[str, Any]
            按时间分组的统计结果
        """
        if summary_df.empty or 'event_start_date' not in summary_df.columns:
            return {}
        
        summary_df = summary_df.copy()
        summary_df['date'] = pd.to_datetime(summary_df['event_start_date'])
        summary_df['year'] = summary_df['date'].dt.year
        summary_df['month'] = summary_df['date'].dt.month
        
        time_stats = {}
        
        # 只统计有交易的事件
        active_df = summary_df[summary_df['num_trades'] > 0] if 'num_trades' in summary_df.columns else summary_df
        
        # 按年份统计
        if len(active_df) > 0:
            yearly_stats = active_df.groupby('year').agg({
                'total_return': ['mean', 'std', 'count'],
                'sharpe_ratio': 'mean',
                'win_rate': 'mean',
                'num_trades': 'sum',
            }).reset_index()
            
            yearly_stats.columns = ['year', 'avg_return', 'std_return', 'event_count',
                                   'avg_sharpe', 'avg_win_rate', 'total_trades']
            time_stats['by_year'] = yearly_stats.to_dict('records')
        else:
            time_stats['by_year'] = []
        
        # 按月份统计
        if len(active_df) > 0:
            monthly_stats = active_df.groupby('month').agg({
                'total_return': ['mean', 'std', 'count'],
                'sharpe_ratio': 'mean',
                'win_rate': 'mean',
                'num_trades': 'sum',
            }).reset_index()
            
            monthly_stats.columns = ['month', 'avg_return', 'std_return', 'event_count',
                                    'avg_sharpe', 'avg_win_rate', 'total_trades']
            time_stats['by_month'] = monthly_stats.to_dict('records')
        else:
            time_stats['by_month'] = []
        
        return time_stats
    
    @staticmethod
    def analyze_return_distribution(summary_df: pd.DataFrame) -> Dict[str, Any]:
        """
        收益分布统计分析
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
            
        Returns
        -------
        Dict[str, Any]
            收益分布统计结果（分位数、偏度、峰度、VaR、CVaR等）
        """
        if summary_df.empty or 'total_return' not in summary_df.columns:
            return {}
        
        # 只统计有交易的事件（num_trades > 0）
        if 'num_trades' in summary_df.columns:
            returns = summary_df[summary_df['num_trades'] > 0]['total_return']
        else:
            returns = summary_df['total_return']
            returns = returns[returns != 0]  # 如果没有num_trades列，则过滤零收益
        
        if len(returns) < 3:
            return {}
        
        # 基本统计量
        stats_dict = {
            'count': len(returns),
            'mean': float(returns.mean()),
            'std': float(returns.std()),
            'min': float(returns.min()),
            'max': float(returns.max()),
            'median': float(returns.median()),
        }
        
        # 分位数
        percentiles = [5, 10, 25, 50, 75, 90, 95]
        for p in percentiles:
            stats_dict[f'percentile_{p}'] = float(returns.quantile(p / 100.0))
        
        # 偏度和峰度
        if len(returns) >= 3:
            stats_dict['skewness'] = float(stats.skew(returns))
            stats_dict['kurtosis'] = float(stats.kurtosis(returns))
        
        # VaR和CVaR（95%置信水平）
        var_95 = returns.quantile(0.05)
        cvar_95 = returns[returns <= var_95].mean()
        stats_dict['var_95'] = float(var_95)
        stats_dict['cvar_95'] = float(cvar_95)
        
        # VaR和CVaR（99%置信水平）
        var_99 = returns.quantile(0.01)
        cvar_99 = returns[returns <= var_99].mean()
        stats_dict['var_99'] = float(var_99)
        stats_dict['cvar_99'] = float(cvar_99)
        
        return stats_dict
    
    @staticmethod
    def analyze_trade_behavior(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        交易行为统计分析
        
        Parameters
        ----------
        results : List[Dict[str, Any]]
            回测结果列表
            
        Returns
        -------
        Dict[str, Any]
            交易行为统计结果
        """
        if not results:
            return {}
        
        trade_counts = []
        transaction_costs = []
        holding_periods = []
        
        for result in results:
            trade_count = result.get('num_trades', 0)
            trade_counts.append(trade_count)
            
            transaction_cost = result.get('total_transaction_cost', 0)
            transaction_costs.append(transaction_cost)
            
            # 计算平均持仓时间（如果有交易）
            if trade_count > 0 and result.get('positions'):
                positions = result['positions']
                # 计算有持仓的天数
                weights = [p['weight'] for p in positions]
                holding_days = sum(1 for w in weights if w > 0.01)
                if holding_days > 0:
                    holding_periods.append(holding_days)
        
        stats_dict = {
            'total_events': len(results),
            'events_with_trades': sum(1 for c in trade_counts if c > 0),
            'avg_trade_count': float(np.mean(trade_counts)) if trade_counts else 0.0,
            'median_trade_count': float(np.median(trade_counts)) if trade_counts else 0.0,
            'max_trade_count': int(np.max(trade_counts)) if trade_counts else 0,
            'min_trade_count': int(np.min(trade_counts)) if trade_counts else 0,
            'total_trades': int(sum(trade_counts)),
            'avg_transaction_cost': float(np.mean(transaction_costs)) if transaction_costs else 0.0,
            'total_transaction_cost': float(sum(transaction_costs)),
            'avg_holding_period': float(np.mean(holding_periods)) if holding_periods else 0.0,
            'median_holding_period': float(np.median(holding_periods)) if holding_periods else 0.0,
        }
        
        # 计算换手率（如果有足够数据）
        if trade_counts:
            stats_dict['turnover_rate'] = float(np.mean(trade_counts) / max(1, stats_dict['avg_holding_period']))
        
        return stats_dict
    
    @staticmethod
    def calculate_risk_metrics(summary_df: pd.DataFrame) -> Dict[str, Any]:
        """
        计算风险指标
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
            
        Returns
        -------
        Dict[str, Any]
            风险指标结果
        """
        if summary_df.empty:
            return {}
        
        # 只统计有交易的事件
        if 'num_trades' in summary_df.columns:
            active_df = summary_df[summary_df['num_trades'] > 0]
            returns = active_df['total_return']
            drawdowns = active_df['max_drawdown']
        else:
            returns = summary_df['total_return']
            returns = returns[returns != 0]
            drawdowns = summary_df['max_drawdown']
            drawdowns = drawdowns[drawdowns != 0]
        
        if len(returns) < 3:
            return {}
        
        risk_metrics = {
            'volatility': float(returns.std()),
            'downside_volatility': float(returns[returns < 0].std()) if len(returns[returns < 0]) > 0 else 0.0,
            'max_drawdown': float(drawdowns.min()) if len(drawdowns) > 0 else 0.0,
            'avg_drawdown': float(drawdowns.mean()) if len(drawdowns) > 0 else 0.0,
        }
        
        # 计算下行风险（只考虑负收益）
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0:
            risk_metrics['downside_deviation'] = float(negative_returns.std())
        
        # 计算最大回撤的分布（只考虑有交易的事件）
        if len(drawdowns) > 0:
            risk_metrics['max_drawdown_mean'] = float(drawdowns.mean())
            risk_metrics['max_drawdown_std'] = float(drawdowns.std())
            risk_metrics['max_drawdown_min'] = float(drawdowns.min())
            risk_metrics['max_drawdown_max'] = float(drawdowns.max())
        
        return risk_metrics
    
    @staticmethod
    def generate_comprehensive_analysis(
        summary_df: pd.DataFrame,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        生成综合分析报告
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
        results : List[Dict[str, Any]]
            回测结果列表
            
        Returns
        -------
        Dict[str, Any]
            综合分析结果
        """
        analysis = {
            'summary': {
                'total_events': len(summary_df),
                'avg_return': float(summary_df['total_return'].mean()),
                'total_return': float(summary_df['total_return'].sum()),
                'avg_sharpe_ratio': float(summary_df['sharpe_ratio'].mean()),
                'avg_max_drawdown': float(summary_df['max_drawdown'].mean()),
                'avg_win_rate': float(summary_df['win_rate'].mean()),
                'total_trades': int(summary_df['num_trades'].sum()),
                'total_transaction_cost': float(summary_df['total_transaction_cost'].sum()),
            },
            'by_cluster': BacktestAnalyzer.analyze_by_cluster(summary_df),
            'by_time': BacktestAnalyzer.analyze_by_time(summary_df),
            'return_distribution': BacktestAnalyzer.analyze_return_distribution(summary_df),
            'trade_behavior': BacktestAnalyzer.analyze_trade_behavior(results),
            'risk_metrics': BacktestAnalyzer.calculate_risk_metrics(summary_df),
        }
        
        return analysis


"""实测报告生成器模块"""

import json
import math
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 使用黑体或DejaVu Sans
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题


class RealTestReportGenerator:
    """实测报告生成器"""
    
    def __init__(self, output_dir: str = "output/real_test"):
        """
        初始化报告生成器
        
        Parameters
        ----------
        output_dir : str
            输出目录路径
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir = self.output_dir / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, str]:
        """
        生成完整的实测报告
        
        Parameters
        ----------
        analysis_result : Dict[str, Any]
            实测分析结果字典（来自RealTestAnalyzer）
        
        Returns
        -------
        Dict[str, str]
            生成的文件路径字典
        """
        print("\n=== 生成实测报告 ===")
        
        # 生成JSON报告
        json_path = self._generate_json_report(analysis_result)
        print(f"JSON报告已保存: {json_path}")
        
        # 生成CSV文件
        volatility_csv_path = self._generate_volatility_csv(analysis_result)
        portfolio_csv_path = self._generate_portfolio_returns_csv(analysis_result)
        result_files = {
            'json_report': str(json_path),
            'volatility_csv': str(volatility_csv_path),
            'portfolio_csv': str(portfolio_csv_path),
        }
        
        if 'optimized_portfolio_returns' in analysis_result:
            optimized_csv_path = self._generate_optimized_returns_csv(analysis_result)
            result_files['optimized_portfolio_csv'] = str(optimized_csv_path)
            print(f"优化后投资组合收益率CSV已保存: {optimized_csv_path}")
        
        print(f"波动率预测CSV已保存: {volatility_csv_path}")
        print(f"投资组合收益率CSV已保存: {portfolio_csv_path}")
        
        # 生成可视化图表
        features_fig_path = self._generate_features_plot(analysis_result)
        volatility_fig_path = self._generate_volatility_plot(analysis_result)
        portfolio_fig_path = self._generate_portfolio_returns_plot(analysis_result)
        print(f"前期特征图已保存: {features_fig_path}")
        print(f"波动率预测图已保存: {volatility_fig_path}")
        print(f"投资组合收益率图已保存: {portfolio_fig_path}")
        
        result_files.update({
            'features_figure': str(features_fig_path),
            'volatility_figure': str(volatility_fig_path),
            'portfolio_figure': str(portfolio_fig_path),
        })
        
        return result_files
    
    def _convert_nan_to_none(self, obj):
        """
        递归转换 NaN 和 Inf 为 None（JSON兼容）
        
        Parameters
        ----------
        obj : Any
            待转换的对象
        
        Returns
        -------
        Any
            转换后的对象
        """
        if isinstance(obj, dict):
            return {k: self._convert_nan_to_none(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_nan_to_none(item) for item in obj]
        elif isinstance(obj, (float, np.floating)):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        elif isinstance(obj, (int, np.integer)):
            return int(obj)
        elif pd.isna(obj):
            return None
        return obj
    
    def _generate_json_report(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成JSON报告"""
        report = {
            'event_info': {
                'event_start_date': analysis_result['event_start_date'],
                'event_end_date': analysis_result['event_end_date'],
                'stock_codes': analysis_result['stock_codes'],
                'n_stocks': len(analysis_result['stock_codes']),
            },
            'early_features': analysis_result['early_features'],
            'classification_result': {
                'predicted_cluster': int(analysis_result['predicted_cluster']),
                'cluster_probabilities': analysis_result['predicted_cluster_proba'],
            },
            'intensity_prediction': {
                'predicted_intensity': analysis_result.get('predicted_intensity'),
            } if analysis_result.get('predicted_intensity') is not None else None,
            'volatility_forecast': {
                'n_days': len(analysis_result['volatility_forecast']),
                'mean_variance': float(analysis_result['volatility_forecast'].mean()),
                'std_variance': float(analysis_result['volatility_forecast'].std()),
                'min_variance': float(analysis_result['volatility_forecast'].min()),
                'max_variance': float(analysis_result['volatility_forecast'].max()),
            },
            'portfolio_returns': {
                'n_days': len(analysis_result['portfolio_returns']),
                'total_return': float(analysis_result['portfolio_returns'].sum()),
                'mean_return': float(analysis_result['portfolio_returns'].mean()),
                'std_return': float(analysis_result['portfolio_returns'].std()),
                'cumulative_return': float((1 + analysis_result['portfolio_returns']).prod() - 1),
            },
            'optimized_portfolio_returns': self._format_optimized_returns(analysis_result) if 'optimized_portfolio_returns' in analysis_result else None,
            'statistics': self._calculate_statistics(analysis_result),
        }
        
        # 转换NaN和Inf为None（JSON兼容）
        report = self._convert_nan_to_none(report)
        
        json_path = self.output_dir / "report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        return json_path
    
    def _generate_volatility_csv(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成波动率预测CSV文件"""
        volatility_df = pd.DataFrame({
            'date': analysis_result['volatility_forecast'].index,
            'variance': analysis_result['volatility_forecast'].values,
            'volatility': np.sqrt(analysis_result['volatility_forecast'].values),  # 标准差
        })
        
        csv_path = self.output_dir / "volatility_forecast.csv"
        volatility_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        return csv_path
    
    def _generate_portfolio_returns_csv(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成投资组合收益率CSV文件"""
        portfolio_df = pd.DataFrame({
            'date': analysis_result['portfolio_returns'].index,
            'portfolio_return': analysis_result['portfolio_returns'].values,
            'cumulative_return': (1 + analysis_result['portfolio_returns']).cumprod() - 1,
        })
        
        csv_path = self.output_dir / "portfolio_returns.csv"
        portfolio_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        return csv_path
    
    def _generate_optimized_returns_csv(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成优化后投资组合收益率CSV文件"""
        if 'optimized_portfolio_returns' not in analysis_result:
            raise ValueError("优化后的收益率数据不存在")
        
        optimized_returns = analysis_result['optimized_portfolio_returns']
        opt_info = analysis_result.get('optimization_info', {})
        
        portfolio_df = pd.DataFrame({
            'date': optimized_returns.index,
            'optimized_return': optimized_returns.values,
            'cumulative_return': (1 + optimized_returns).cumprod() - 1,
        })
        
        # 添加权重和CVaR信息（如果存在）
        if 'daily_weights' in opt_info:
            portfolio_df['weight'] = opt_info['daily_weights'].values
        if 'daily_cvars' in opt_info:
            portfolio_df['cvar'] = opt_info['daily_cvars'].values
        
        csv_path = self.output_dir / "optimized_portfolio_returns.csv"
        portfolio_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        return csv_path
    
    def _generate_features_plot(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成前期特征条形图"""
        early_features = analysis_result['early_features']
        
        # 提取特征值
        feature_names = [f'F{i}' for i in range(1, 19)]
        feature_values = [early_features.get(f, 0.0) for f in feature_names]
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(14, 8))
        bars = ax.bar(range(len(feature_names)), feature_values, color='steelblue', alpha=0.7)
        
        # 设置标签
        ax.set_xlabel('特征编号', fontsize=12)
        ax.set_ylabel('特征值', fontsize=12)
        ax.set_title('事件前期特征（F1-F18）', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(feature_names)))
        ax.set_xticklabels(feature_names, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, feature_values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}',
                   ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "early_features.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return fig_path
    
    def _generate_volatility_plot(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成波动率预测时序图"""
        volatility_series = analysis_result['volatility_forecast']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 绘制方差
        ax.plot(volatility_series.index, volatility_series.values, 
               marker='o', linewidth=2, markersize=6, label='预测方差', color='coral')
        
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('方差', fontsize=12)
        ax.set_title('波动率预测序列（方差）', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        
        # 格式化x轴日期
        ax.tick_params(axis='x', rotation=45)
        plt.setp(ax.xaxis.get_majorticklabels(), ha='right')
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "volatility_forecast.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return fig_path
    
    def _generate_portfolio_returns_plot(
        self,
        analysis_result: Dict[str, Any],
    ) -> Path:
        """生成投资组合收益率时序图"""
        portfolio_returns = analysis_result['portfolio_returns']
        cumulative_returns = (1 + portfolio_returns).cumprod() - 1
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 绘制日收益率
        ax1.plot(portfolio_returns.index, portfolio_returns.values * 100,
                marker='o', linewidth=2, markersize=6, label='日收益率', color='steelblue')
        ax1.axhline(y=0, color='r', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlabel('日期', fontsize=12)
        ax1.set_ylabel('收益率 (%)', fontsize=12)
        ax1.set_title('投资组合日收益率', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # 绘制累计收益率
        ax2.plot(cumulative_returns.index, cumulative_returns.values * 100,
                marker='s', linewidth=2, markersize=6, label='累计收益率', color='green')
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('日期', fontsize=12)
        ax2.set_ylabel('累计收益率 (%)', fontsize=12)
        ax2.set_title('投资组合累计收益率', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        plt.setp(ax1.xaxis.get_majorticklabels(), ha='right')
        plt.setp(ax2.xaxis.get_majorticklabels(), ha='right')
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "portfolio_returns.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return fig_path
    
    def _calculate_statistics(
        self,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, float]:
        """计算关键统计指标"""
        portfolio_returns = analysis_result['portfolio_returns']
        volatility_forecast = analysis_result['volatility_forecast']
        
        # 投资组合收益率统计
        total_return = float(portfolio_returns.sum())
        cumulative_return = float((1 + portfolio_returns).prod() - 1)
        mean_return = float(portfolio_returns.mean())
        std_return = float(portfolio_returns.std())
        
        # 计算夏普比率（假设无风险利率为0）
        sharpe_ratio = float(mean_return / std_return) if std_return > 0 else 0.0
        
        # 计算最大回撤
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = float(drawdown.min())
        
        # 波动率统计
        mean_volatility = float(np.sqrt(volatility_forecast.mean()))
        std_volatility = float(np.sqrt(volatility_forecast.std()))
        
        stats = {
            'portfolio_total_return': total_return,
            'portfolio_cumulative_return': cumulative_return,
            'portfolio_mean_return': mean_return,
            'portfolio_std_return': std_return,
            'portfolio_sharpe_ratio': sharpe_ratio,
            'portfolio_max_drawdown': max_drawdown,
            'volatility_mean': mean_volatility,
            'volatility_std': std_volatility,
        }
        
        # 添加优化后的收益率统计（如果存在）
        if 'optimized_portfolio_returns' in analysis_result:
            optimized_returns = analysis_result['optimized_portfolio_returns']
            opt_total_return = float(optimized_returns.sum())
            opt_cumulative_return = float((1 + optimized_returns).prod() - 1)
            opt_mean_return = float(optimized_returns.mean())
            opt_std_return = float(optimized_returns.std())
            opt_sharpe_ratio = float(opt_mean_return / opt_std_return) if opt_std_return > 0 else 0.0
            
            opt_cumulative = (1 + optimized_returns).cumprod()
            opt_running_max = opt_cumulative.expanding().max()
            opt_drawdown = (opt_cumulative - opt_running_max) / opt_running_max
            opt_max_drawdown = float(opt_drawdown.min())
            
            stats.update({
                'optimized_total_return': opt_total_return,
                'optimized_cumulative_return': opt_cumulative_return,
                'optimized_mean_return': opt_mean_return,
                'optimized_std_return': opt_std_return,
                'optimized_sharpe_ratio': opt_sharpe_ratio,
                'optimized_max_drawdown': opt_max_drawdown,
            })
            
            # 添加优化信息
            if 'optimization_info' in analysis_result:
                opt_info = analysis_result['optimization_info']
                stats.update({
                    'optimized_mean_weight': opt_info.get('mean_weight', 0.0),
                    'optimized_num_trades': opt_info.get('num_trades', 0),
                    'optimized_total_transaction_cost': opt_info.get('total_transaction_cost', 0.0),
                })
        
        return stats
    
    def _format_optimized_returns(
        self,
        analysis_result: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """格式化优化后的收益率信息"""
        if 'optimized_portfolio_returns' not in analysis_result:
            return None
        
        optimized_returns = analysis_result['optimized_portfolio_returns']
        opt_info = analysis_result.get('optimization_info', {})
        
        return {
            'n_days': len(optimized_returns),
            'total_return': float(optimized_returns.sum()),
            'mean_return': float(optimized_returns.mean()),
            'std_return': float(optimized_returns.std()),
            'cumulative_return': float((1 + optimized_returns).prod() - 1),
            'mean_weight': opt_info.get('mean_weight', 0.0),
            'num_trades': opt_info.get('num_trades', 0),
            'total_transaction_cost': opt_info.get('total_transaction_cost', 0.0),
        }


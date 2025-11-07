"""回测结果可视化模块"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Any
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from scipy import stats

# 导入字体设置函数
from .visualizer import setup_chinese_font, get_chinese_font

# 初始化字体设置
setup_chinese_font()


class BacktestVisualizer:
    """回测结果可视化器"""
    
    @staticmethod
    def plot_cumulative_returns(
        results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
        dpi: int = 300,
    ):
        """
        绘制累计收益曲线（按事件、按聚类分组）
        
        Parameters
        ----------
        results : List[Dict[str, Any]]
            回测结果列表，每个结果包含 positions 列表
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if not results:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # 按事件绘制累计收益
        colors = plt.cm.tab20(np.linspace(0, 1, len(results)))
        for idx, result in enumerate(results):
            if not result.get('positions'):
                continue
            
            positions = result['positions']
            dates = [pd.to_datetime(p['date']) for p in positions]
            returns = [p['return'] for p in positions]
            capital = [p['capital'] for p in positions]
            
            cumulative_returns = [(c - 1.0) * 100 for c in capital]  # 转换为百分比
            
            event_date = result.get('event_start_date', f'事件{idx+1}')
            cluster = result.get('predicted_cluster', '?')
            label = f"{event_date} (簇{cluster})"
            
            ax1.plot(dates, cumulative_returns, 
                    linewidth=1.5, alpha=0.6, color=colors[idx])
        
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_ylabel('累计收益率 (%)', fontsize=12, fontweight='bold')
        ax1.set_title('各事件累计收益曲线', fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 按聚类分组绘制平均累计收益
        cluster_data = {}
        for result in results:
            if not result.get('positions'):
                continue
            
            cluster = result.get('predicted_cluster', -1)
            if cluster not in cluster_data:
                cluster_data[cluster] = []
            
            positions = result['positions']
            dates = [pd.to_datetime(p['date']) for p in positions]
            capital = [p['capital'] for p in positions]
            cumulative_returns = [(c - 1.0) * 100 for c in capital]
            
            cluster_data[cluster].append({
                'dates': dates,
                'returns': cumulative_returns
            })
        
        cluster_colors = {0: '#2E86AB', 1: '#A23B72', 2: '#F18F01'}
        cluster_names = {0: '簇0', 1: '簇1', 2: '簇2'}
        
        for cluster, data_list in cluster_data.items():
            if not data_list:
                continue
            
            # 对齐所有序列到相同的时间点（取并集）
            all_dates = set()
            for data in data_list:
                all_dates.update(data['dates'])
            all_dates = sorted(all_dates)
            
            # 插值到统一时间点
            aligned_returns = []
            for data in data_list:
                series = pd.Series(data['returns'], index=data['dates'])
                aligned = series.reindex(all_dates, method='ffill').fillna(0)
                aligned_returns.append(aligned.values)
            
            if aligned_returns:
                mean_returns = np.mean(aligned_returns, axis=0)
                std_returns = np.std(aligned_returns, axis=0)
                
                color = cluster_colors.get(cluster, '#666666')
                label = cluster_names.get(cluster, f'簇{cluster}')
                
                ax2.plot(all_dates, mean_returns, 
                        linewidth=2.5, color=color, label=f'{label} (平均)', alpha=0.8)
                ax2.fill_between(all_dates, 
                                mean_returns - std_returns,
                                mean_returns + std_returns,
                                alpha=0.2, color=color)
        
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_ylabel('累计收益率 (%)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('日期', fontsize=12, fontweight='bold')
        ax2.set_title('按聚类分组的平均累计收益曲线（含标准差区间）', fontsize=14, fontweight='bold', pad=15)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.legend(loc='best', fontsize=10)
        
        # 设置日期格式
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"累计收益曲线已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_drawdown(
        results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        figsize: tuple = (14, 6),
        dpi: int = 300,
    ):
        """
        绘制回撤曲线
        
        Parameters
        ----------
        results : List[Dict[str, Any]]
            回测结果列表
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if not results:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # 计算每个事件的回撤序列
        for idx, result in enumerate(results):
            if not result.get('positions'):
                continue
            
            positions = result['positions']
            dates = [pd.to_datetime(p['date']) for p in positions]
            capital = [p['capital'] for p in positions]
            
            # 计算回撤
            cumulative = np.array(capital)
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max * 100  # 转换为百分比
            
            ax.plot(dates, drawdown, linewidth=1.5, alpha=0.6)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax.fill_between(ax.get_xlim(), -100, 0, alpha=0.1, color='red')
        ax.set_ylabel('回撤 (%)', fontsize=12, fontweight='bold')
        ax.set_xlabel('日期', fontsize=12, fontweight='bold')
        ax.set_title('各事件回撤曲线', fontsize=14, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 设置日期格式
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"回撤曲线已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_position_weights(
        results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
        dpi: int = 300,
    ):
        """
        绘制持仓权重变化
        
        Parameters
        ----------
        results : List[Dict[str, Any]]
            回测结果列表
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if not results:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        # 选择有交易的事件（至少有一个非零权重）
        active_results = []
        for result in results:
            if not result.get('positions'):
                continue
            positions = result['positions']
            weights = [p['weight'] for p in positions]
            if max(weights) > 0.01:  # 至少有一个权重大于1%
                active_results.append(result)
        
        if not active_results:
            print("警告: 没有找到有持仓的事件")
            return
        
        # 限制显示的事件数量（最多12个，改为3x4布局）
        if len(active_results) > 12:
            # 按交易次数排序，选择交易最多的
            active_results.sort(key=lambda x: x.get('num_trades', 0), reverse=True)
            active_results = active_results[:12]
            print(f"警告: 事件数量过多，仅显示交易次数最多的12个事件")
        
        n_plots = len(active_results)
        n_cols = 3
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows), sharex=True, sharey=True)
        if n_plots == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, result in enumerate(active_results):
            ax = axes[idx]
            
            positions = result['positions']
            dates = [pd.to_datetime(p['date']) for p in positions]
            weights = [p['weight'] * 100 for p in positions]  # 转换为百分比
            
            event_date = result.get('event_start_date', f'事件{idx+1}')
            cluster = result.get('predicted_cluster', '?')
            num_trades = result.get('num_trades', 0)
            
            ax.plot(dates, weights, linewidth=2.5, marker='o', markersize=4, alpha=0.8)
            ax.fill_between(dates, 0, weights, alpha=0.3)
            ax.set_title(f"{event_date} (簇{cluster}, {num_trades}次交易)", fontsize=11, fontweight='bold')
            ax.set_ylabel('持仓权重 (%)', fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if weights:
                ax.set_ylim([0, max(100, max(weights) * 1.1)])
            else:
                ax.set_ylim([0, 100])
        
        # 隐藏多余的子图
        for idx in range(n_plots, len(axes)):
            axes[idx].set_visible(False)
        
        # 设置底部子图的x轴标签
        for ax in axes[-n_cols:]:
            ax.set_xlabel('日期', fontsize=11)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=max(1, len(active_results[0]['positions']) // 10)))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        fig.suptitle('持仓权重变化（按事件，仅显示有持仓的事件）', fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"持仓权重变化图已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_return_distribution(
        summary_df: pd.DataFrame,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 6),
        dpi: int = 300,
    ):
        """
        绘制收益分布直方图
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if summary_df.empty or 'total_return' not in summary_df.columns:
            print("警告: 数据为空或缺少total_return列")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        returns = summary_df['total_return'] * 100  # 转换为百分比
        returns = returns[returns != 0]  # 过滤零收益
        
        if len(returns) == 0:
            print("警告: 没有非零收益数据")
            return
        
        # 左图：直方图
        n_bins = min(30, max(10, int(np.sqrt(len(returns)))))
        ax1.hist(returns, bins=n_bins, alpha=0.7, color='#2E86AB', edgecolor='black', linewidth=0.5)
        ax1.axvline(x=returns.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'均值: {returns.mean():.2f}%')
        ax1.axvline(x=returns.median(), color='green', linestyle='--', linewidth=2,
                   label=f'中位数: {returns.median():.2f}%')
        ax1.set_xlabel('收益率 (%)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('频数', fontsize=12, fontweight='bold')
        ax1.set_title('收益分布直方图', fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.legend(loc='best', fontsize=10)
        
        # 右图：按聚类分组的箱线图
        if 'predicted_cluster' in summary_df.columns:
            cluster_data = []
            cluster_labels = []
            for cluster in sorted(summary_df['predicted_cluster'].unique()):
                cluster_returns = summary_df[summary_df['predicted_cluster'] == cluster]['total_return'] * 100
                cluster_returns = cluster_returns[cluster_returns != 0]
                if len(cluster_returns) > 0:
                    cluster_data.append(cluster_returns.values)
                    cluster_labels.append(f'簇{cluster}')
            
            if cluster_data:
                bp = ax2.boxplot(cluster_data, labels=cluster_labels, patch_artist=True)
                for patch, color in zip(bp['boxes'], ['#2E86AB', '#A23B72', '#F18F01']):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                ax2.set_ylabel('收益率 (%)', fontsize=12, fontweight='bold')
                ax2.set_title('按聚类分组的收益分布箱线图', fontsize=14, fontweight='bold', pad=15)
                ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
                ax2.spines['top'].set_visible(False)
                ax2.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"收益分布图已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_cluster_comparison(
        summary_df: pd.DataFrame,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 10),
        dpi: int = 300,
    ):
        """
        绘制按聚类分组的收益对比
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if summary_df.empty or 'predicted_cluster' not in summary_df.columns:
            print("警告: 数据为空或缺少predicted_cluster列")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        clusters = sorted(summary_df['predicted_cluster'].unique())
        cluster_colors = {0: '#2E86AB', 1: '#A23B72', 2: '#F18F01'}
        cluster_labels = [f'簇{c}' for c in clusters]
        
        # 1. 平均收益率对比
        ax = axes[0]
        cluster_returns = []
        for cluster in clusters:
            cluster_data = summary_df[summary_df['predicted_cluster'] == cluster]
            returns = cluster_data['total_return'] * 100
            returns = returns[returns != 0]
            if len(returns) > 0:
                cluster_returns.append(returns.mean())
            else:
                cluster_returns.append(0.0)
        
        if cluster_returns:
            bars = ax.bar(cluster_labels, cluster_returns, 
                         color=[cluster_colors.get(c, '#666666') for c in clusters],
                         alpha=0.7, edgecolor='black', linewidth=1)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
            ax.set_ylabel('平均收益率 (%)', fontsize=12, fontweight='bold')
            ax.set_title('按聚类分组的平均收益率', fontsize=13, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.01:  # 只显示非零值
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=10)
        
        # 2. 夏普比率对比
        ax = axes[1]
        cluster_sharpes = []
        for cluster in clusters:
            cluster_data = summary_df[summary_df['predicted_cluster'] == cluster]
            sharpes = cluster_data['sharpe_ratio']
            sharpes = sharpes[sharpes != 0]
            if len(sharpes) > 0:
                cluster_sharpes.append(sharpes.mean())
            else:
                cluster_sharpes.append(0.0)
        
        if cluster_sharpes:
            bars = ax.bar(cluster_labels, cluster_sharpes,
                         color=[cluster_colors.get(c, '#666666') for c in clusters],
                         alpha=0.7, edgecolor='black', linewidth=1)
            ax.set_ylabel('平均夏普比率', fontsize=12, fontweight='bold')
            ax.set_title('按聚类分组的平均夏普比率', fontsize=13, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.01:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2f}', ha='center', va='bottom' if height > 0 else 'top', fontsize=10)
        
        # 3. 胜率对比
        ax = axes[2]
        cluster_winrates = []
        for cluster in clusters:
            cluster_data = summary_df[summary_df['predicted_cluster'] == cluster]
            winrates = cluster_data['win_rate']
            winrates = winrates[winrates != 0]
            if len(winrates) > 0:
                cluster_winrates.append(winrates.mean() * 100)
            else:
                cluster_winrates.append(0.0)
        
        if cluster_winrates:
            bars = ax.bar(cluster_labels, cluster_winrates,
                         color=[cluster_colors.get(c, '#666666') for c in clusters],
                         alpha=0.7, edgecolor='black', linewidth=1)
            ax.set_ylabel('平均胜率 (%)', fontsize=12, fontweight='bold')
            ax.set_title('按聚类分组的平均胜率', fontsize=13, fontweight='bold', pad=15)
            ax.set_ylim([0, 100])
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.01:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # 4. 交易次数对比
        ax = axes[3]
        cluster_trades = []
        for cluster in clusters:
            cluster_data = summary_df[summary_df['predicted_cluster'] == cluster]
            trades = cluster_data['num_trades']
            if len(trades) > 0:
                cluster_trades.append(trades.mean())
            else:
                cluster_trades.append(0.0)
        
        if cluster_trades:
            bars = ax.bar(cluster_labels, cluster_trades,
                         color=[cluster_colors.get(c, '#666666') for c in clusters],
                         alpha=0.7, edgecolor='black', linewidth=1)
            ax.set_ylabel('平均交易次数', fontsize=12, fontweight='bold')
            ax.set_title('按聚类分组的平均交易次数', fontsize=13, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.01:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"聚类对比图已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_temporal_analysis(
        summary_df: pd.DataFrame,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
        dpi: int = 300,
    ):
        """
        绘制时间序列分析（按年份、月份）
        
        Parameters
        ----------
        summary_df : pd.DataFrame
            回测汇总DataFrame
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if summary_df.empty or 'event_start_date' not in summary_df.columns:
            print("警告: 数据为空或缺少event_start_date列")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # 转换日期
        summary_df = summary_df.copy()
        summary_df['date'] = pd.to_datetime(summary_df['event_start_date'])
        summary_df['year'] = summary_df['date'].dt.year
        summary_df['month'] = summary_df['date'].dt.month
        
        # 上图：按年份统计
        yearly_stats = summary_df.groupby('year')['total_return'].agg(['mean', 'count']).reset_index()
        yearly_stats['mean'] = yearly_stats['mean'] * 100  # 转换为百分比
        
        ax1_twin = ax1.twinx()
        bars = ax1.bar(yearly_stats['year'], yearly_stats['mean'],
                      alpha=0.7, color='#2E86AB', edgecolor='black', linewidth=1, width=0.6)
        line = ax1_twin.plot(yearly_stats['year'], yearly_stats['count'],
                            marker='o', linewidth=2, color='red', markersize=8, label='事件数')
        
        ax1.set_xlabel('年份', fontsize=12, fontweight='bold')
        ax1.set_ylabel('平均收益率 (%)', fontsize=12, fontweight='bold', color='#2E86AB')
        ax1_twin.set_ylabel('事件数量', fontsize=12, fontweight='bold', color='red')
        ax1.set_title('按年份统计的平均收益率和事件数量', fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax1.spines['top'].set_visible(False)
        ax1.tick_params(axis='y', labelcolor='#2E86AB')
        ax1_twin.tick_params(axis='y', labelcolor='red')
        ax1_twin.legend(loc='upper right')
        # 设置x轴刻度为整数年份
        ax1.set_xticks(yearly_stats['year'])
        ax1.set_xticklabels(yearly_stats['year'], rotation=45, ha='right')
        
        # 添加数值标签
        for idx, bar in enumerate(bars):
            height = bar.get_height()
            if abs(height) > 0.01:  # 只显示非零值
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)
        
        # 下图：按月份统计
        monthly_stats = summary_df.groupby('month')['total_return'].agg(['mean', 'count']).reset_index()
        monthly_stats['mean'] = monthly_stats['mean'] * 100
        
        # 确保所有月份都有数据（如果没有，填充0）
        all_months = pd.DataFrame({'month': range(1, 13)})
        monthly_stats = all_months.merge(monthly_stats, on='month', how='left').fillna(0)
        
        ax2_twin = ax2.twinx()
        bars = ax2.bar(monthly_stats['month'], monthly_stats['mean'],
                      alpha=0.7, color='#A23B72', edgecolor='black', linewidth=1, width=0.6)
        line = ax2_twin.plot(monthly_stats['month'], monthly_stats['count'],
                            marker='o', linewidth=2, color='red', markersize=8, label='事件数')
        
        ax2.set_xlabel('月份', fontsize=12, fontweight='bold')
        ax2.set_ylabel('平均收益率 (%)', fontsize=12, fontweight='bold', color='#A23B72')
        ax2_twin.set_ylabel('事件数量', fontsize=12, fontweight='bold', color='red')
        ax2.set_title('按月份统计的平均收益率和事件数量', fontsize=14, fontweight='bold', pad=15)
        ax2.set_xticks(range(1, 13))
        ax2.set_xticklabels(['1月', '2月', '3月', '4月', '5月', '6月',
                            '7月', '8月', '9月', '10月', '11月', '12月'])
        ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax2.spines['top'].set_visible(False)
        ax2.tick_params(axis='y', labelcolor='#A23B72')
        ax2_twin.tick_params(axis='y', labelcolor='red')
        ax2_twin.legend(loc='upper right')
        
        # 添加数值标签
        for idx, bar in enumerate(bars):
            height = bar.get_height()
            if abs(height) > 0.01:
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"时间序列分析图已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_trade_analysis(
        results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
        dpi: int = 300,
    ):
        """
        绘制交易行为分析
        
        Parameters
        ----------
        results : List[Dict[str, Any]]
            回测结果列表
        output_path : str, optional
            输出文件路径
        figsize : tuple
            图表大小
        dpi : int
            图表分辨率
        """
        if not results:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 左图：交易次数分布
        trade_counts = [r.get('num_trades', 0) for r in results]
        trade_counts = [c for c in trade_counts if c > 0]  # 过滤零交易
        
        if trade_counts:
            n_bins = min(20, max(5, int(np.sqrt(len(trade_counts)))))
            ax1.hist(trade_counts, bins=n_bins, alpha=0.7, color='#2E86AB', 
                    edgecolor='black', linewidth=0.5)
            ax1.axvline(x=np.mean(trade_counts), color='red', linestyle='--', linewidth=2,
                       label=f'均值: {np.mean(trade_counts):.1f}')
            ax1.set_xlabel('交易次数', fontsize=12, fontweight='bold')
            ax1.set_ylabel('频数', fontsize=12, fontweight='bold')
            ax1.set_title('交易次数分布', fontsize=14, fontweight='bold', pad=15)
            ax1.grid(True, alpha=0.3, linestyle='--')
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)
            ax1.legend(loc='best', fontsize=10)
        
        # 右图：交易成本分布
        transaction_costs = [r.get('total_transaction_cost', 0) for r in results]
        transaction_costs = [c for c in transaction_costs if c > 0]  # 过滤零成本
        
        if transaction_costs:
            n_bins = min(20, max(5, int(np.sqrt(len(transaction_costs)))))
            ax2.hist(transaction_costs, bins=n_bins, alpha=0.7, color='#A23B72',
                    edgecolor='black', linewidth=0.5)
            ax2.axvline(x=np.mean(transaction_costs), color='red', linestyle='--', linewidth=2,
                       label=f'均值: {np.mean(transaction_costs):.6f}')
            ax2.set_xlabel('交易成本', fontsize=12, fontweight='bold')
            ax2.set_ylabel('频数', fontsize=12, fontweight='bold')
            ax2.set_title('交易成本分布', fontsize=14, fontweight='bold', pad=15)
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            ax2.legend(loc='best', fontsize=10)
        
        plt.tight_layout()
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"交易行为分析图已保存至: {output_path}")
            plt.close()
        else:
            plt.show()


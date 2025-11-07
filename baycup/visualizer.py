"""事件分析结果可视化模块"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from scipy import stats

# 设置中文字体 - 强制使用SimHei
def setup_chinese_font():
    """设置中文字体为SimHei，解决中文乱码问题"""
    # 强制设置字体为SimHei（优先级最高）
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 仅使用SimHei
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 尝试直接设置字体属性
    try:
        # 清除matplotlib字体缓存，强制重新加载
        font_manager._load_fontmanager(try_read_cache=False)
    except:
        pass

# 获取SimHei字体属性（用于显式指定字体）
def get_chinese_font(size=12):
    """获取SimHei字体属性"""
    return font_manager.FontProperties(family='SimHei', size=size)

# 初始化字体设置
setup_chinese_font()


class EventVisualizer:
    """事件分析结果可视化器"""
    
    @staticmethod
    def plot_intensity_breadth(
        result: pd.DataFrame,
        output_path: Optional[str] = None,
        event_info: Optional[dict] = None,
        figsize: tuple = (12, 8),
        dpi: int = 300,
    ):
        """
        绘制事件强度与广度序列图表
        
        Parameters
        ----------
        result : pd.DataFrame
            包含 date, intensity, breadth 列的DataFrame
        output_path : str, optional
            输出文件路径，如果为None则显示图表
        event_info : dict, optional
            事件信息字典，包含 event_start_date, stock_count, event_description 等
        figsize : tuple
            图表大小，默认 (12, 8)
        dpi : int
            图表分辨率，默认 300
        """
        if result.empty:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        # 根据是否有kernel_0数据决定子图数量（kernel_0对应原来的total_impact）
        has_kernel_0 = 'kernel_0' in result.columns
        
        if has_kernel_0:
            # 创建3个子图：强度、广度、kernel_0
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize, sharex=True)
        else:
            # 创建2个子图：强度、广度
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # 转换日期
        result = result.copy()
        result['date'] = pd.to_datetime(result['date'])
        result = result.sort_values('date')
        
        # 绘制强度序列
        ax1.plot(result['date'], result['intensity'], 
                linewidth=2, color='#2E86AB', marker='o', markersize=4, alpha=0.7)
        ax1.fill_between(result['date'], result['intensity'], 
                        alpha=0.3, color='#2E86AB')
        ax1.set_ylabel('事件强度 I_E(t)', fontsize=12, fontweight='bold')
        ax1.set_title('事件影响强度时间序列', fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 添加统计信息
        avg_intensity = result['intensity'].mean()
        max_intensity = result['intensity'].max()
        ax1.axhline(y=avg_intensity, color='red', linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'平均强度: {avg_intensity:.6f}')
        ax1.legend(loc='upper right', fontsize=10)
        
        # 绘制广度序列
        ax2.plot(result['date'], result['breadth'], 
                linewidth=2, color='#A23B72', marker='s', markersize=4, alpha=0.7)
        ax2.fill_between(result['date'], result['breadth'], 
                        alpha=0.3, color='#A23B72')
        ax2.set_ylabel('事件广度 B_E(t)', fontsize=12, fontweight='bold')
        ax2.set_title('事件影响广度时间序列', fontsize=14, fontweight='bold', pad=15)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # 添加统计信息
        avg_breadth = result['breadth'].mean()
        max_breadth = result['breadth'].max()
        ax2.axhline(y=avg_breadth, color='green', linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'平均广度: {avg_breadth:.2f}')
        ax2.legend(loc='upper right', fontsize=10)
        
        # 绘制kernel_0序列（基础核，对应原来的total_impact）
        if has_kernel_0:
            ax3.plot(result['date'], result['kernel_0'], 
                    linewidth=2, color='#F18F01', marker='^', markersize=4, alpha=0.7)
            ax3.fill_between(result['date'], result['kernel_0'], 
                            alpha=0.3, color='#F18F01')
            ax3.set_ylabel('核函数0 Y_E(t)^(0)', fontsize=12, fontweight='bold')
            ax3.set_xlabel('日期', fontsize=12, fontweight='bold')
            ax3.set_title('核函数0时间序列 (Y_E(t)^(0) = I_E(t) × B_E(t))', 
                         fontsize=14, fontweight='bold', pad=15)
            ax3.grid(True, alpha=0.3, linestyle='--')
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
            
            # 添加统计信息
            avg_kernel_0 = result['kernel_0'].mean()
            max_kernel_0 = result['kernel_0'].max()
            ax3.axhline(y=avg_kernel_0, color='purple', linestyle='--', 
                       linewidth=1.5, alpha=0.7, label=f'平均值: {avg_kernel_0:.6f}')
            ax3.legend(loc='upper right', fontsize=10)
            # 使用ax3设置日期格式（当有kernel_0时）
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax3.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            # 如果没有kernel_0数据，使用ax2设置日期格式
            ax2.set_xlabel('日期', fontsize=12, fontweight='bold')
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 添加事件信息文本
        if event_info:
            info_text = []
            if 'event_start_date' in event_info:
                info_text.append(f"开始日期: {event_info['event_start_date']}")
            if 'stock_count' in event_info:
                info_text.append(f"股票数量: {event_info['stock_count']}")
            if 'total_trading_days' in event_info:
                info_text.append(f"交易日数: {event_info['total_trading_days']}")
            
            info_str = " | ".join(info_text)
            fig.suptitle(info_str, fontsize=10, y=0.995, alpha=0.7)
        
        plt.tight_layout()
        
        # 保存或显示
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"图表已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_combined(
        result: pd.DataFrame,
        output_path: Optional[str] = None,
        event_info: Optional[dict] = None,
        figsize: tuple = (14, 6),
        dpi: int = 300,
    ):
        """
        绘制强度和广度在同一图表中的组合图
        
        Parameters
        ----------
        result : pd.DataFrame
            包含 date, intensity, breadth 列的DataFrame
        output_path : str, optional
            输出文件路径，如果为None则显示图表
        event_info : dict, optional
            事件信息字典
        figsize : tuple
            图表大小，默认 (14, 6)
        dpi : int
            图表分辨率，默认 300
        """
        if result.empty:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        # 创建图表
        fig, ax1 = plt.subplots(figsize=figsize)
        
        # 转换日期
        result = result.copy()
        result['date'] = pd.to_datetime(result['date'])
        result = result.sort_values('date')
        
        # 绘制强度序列（左Y轴）
        color1 = '#2E86AB'
        ax1.set_xlabel('日期', fontsize=12, fontweight='bold')
        ax1.set_ylabel('事件强度 I_E(t)', fontsize=12, fontweight='bold', color=color1)
        line1 = ax1.plot(result['date'], result['intensity'], 
                        linewidth=2, color=color1, marker='o', markersize=4, 
                        alpha=0.7, label='强度')
        ax1.fill_between(result['date'], result['intensity'], 
                         alpha=0.2, color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # 创建右Y轴绘制广度序列
        ax2 = ax1.twinx()
        color2 = '#A23B72'
        ax2.set_ylabel('事件广度 B_E(t)', fontsize=12, fontweight='bold', color=color2)
        line2 = ax2.plot(result['date'], result['breadth'], 
                        linewidth=2, color=color2, marker='s', markersize=4, 
                        alpha=0.7, label='广度')
        ax2.fill_between(result['date'], result['breadth'], 
                         alpha=0.2, color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        # 如果有kernel_0数据，添加第三个Y轴（kernel_0对应原来的total_impact）
        lines = line1 + line2
        if 'kernel_0' in result.columns:
            ax3 = ax1.twinx()
            ax3.spines['right'].set_position(('outward', 60))
            color3 = '#F18F01'
            ax3.set_ylabel('核函数0 Y_E(t)^(0)', fontsize=11, fontweight='bold', color=color3)
            line3 = ax3.plot(result['date'], result['kernel_0'], 
                            linewidth=2, color=color3, marker='^', markersize=3, 
                            alpha=0.6, label='核函数0', linestyle='--')
            ax3.tick_params(axis='y', labelcolor=color3)
            lines = lines + line3
        
        # 添加图例
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left', fontsize=10)
        
        # 设置标题
        if event_info and 'event_description' in event_info:
            title = event_info['event_description'][:30] + '...' if len(event_info['event_description']) > 30 else event_info['event_description']
            ax1.set_title(f'事件强度与广度时间序列\n{title}', fontsize=13, fontweight='bold', pad=15)
        else:
            ax1.set_title('事件强度与广度时间序列', fontsize=14, fontweight='bold', pad=15)
        
        # 设置日期格式
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 添加统计信息
        avg_intensity = result['intensity'].mean()
        max_intensity = result['intensity'].max()
        avg_breadth = result['breadth'].mean()
        max_breadth = result['breadth'].max()
        
        stats_text = f"平均强度: {avg_intensity:.6f} | 最大强度: {max_intensity:.6f}\n"
        stats_text += f"平均广度: {avg_breadth:.2f} | 最大广度: {max_breadth}"
        
        # 如果有kernel_0数据，添加到统计信息中（kernel_0对应原来的total_impact）
        if 'kernel_0' in result.columns:
            avg_kernel_0 = result['kernel_0'].mean()
            max_kernel_0 = result['kernel_0'].max()
            stats_text += f"\n平均核函数0: {avg_kernel_0:.6f} | 最大核函数0: {max_kernel_0:.6f}"
        
        ax1.text(0.98, 0.98, stats_text, transform=ax1.transAxes, 
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存或显示
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"图表已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_all_kernels(
        result: pd.DataFrame,
        output_path: Optional[str] = None,
        event_info: Optional[dict] = None,
        figsize: tuple = (16, 12),
        dpi: int = 300,
    ):
        """
        绘制所有6个核函数的时间序列
        
        Parameters
        ----------
        result : pd.DataFrame
            包含 date, kernel_0 到 kernel_5 列的DataFrame
        output_path : str, optional
            输出文件路径，如果为None则显示图表
        event_info : dict, optional
            事件信息字典
        figsize : tuple
            图表大小，默认 (16, 12)
        dpi : int
            图表分辨率，默认 300
        """
        if result.empty:
            print("警告: 结果数据为空，无法绘制图表")
            return
        
        # 检查哪些核函数存在
        kernel_cols = [f'kernel_{i}' for i in range(6)]
        available_kernels = [col for col in kernel_cols if col in result.columns]
        
        if not available_kernels:
            print("警告: 结果中未找到核函数数据")
            return
        
        # 创建子图：2行3列，展示6个核函数
        fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)
        axes = axes.flatten()
        
        # 转换日期
        result = result.copy()
        result['date'] = pd.to_datetime(result['date'])
        result = result.sort_values('date')
        
        # 核函数名称（中文）
        kernel_names = {
            'kernel_0': '核函数0：基础核 Y_E(t)0',
            'kernel_1': '核函数1：信号质量核 Y_E(t)1',
            'kernel_2': '核函数2：稳健不对称核 Y_E(t)2',
            'kernel_3': '核函数3：尾部风险核 Y_E(t)3',
            'kernel_4': '核函数4：离散度核 Y_E(t)4',
            'kernel_5': '核函数5：持续性核 Y_E(t)5',
        }
        
        # 颜色方案
        colors = ['#F18F01', '#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D4AF37']
        
        # 绘制每个核函数
        for idx, kernel_col in enumerate(kernel_cols):
            ax = axes[idx]
            
            if kernel_col in available_kernels:
                color = colors[idx]
                ax.plot(result['date'], result[kernel_col], 
                       linewidth=2, color=color, marker='o', markersize=3, alpha=0.7)
                ax.fill_between(result['date'], result[kernel_col], 
                               alpha=0.3, color=color)
                
                # 设置标签和标题
                ax.set_ylabel(kernel_names[kernel_col], fontsize=10, fontweight='bold')
                ax.set_title(kernel_names[kernel_col], fontsize=11, fontweight='bold', pad=10)
                
                # 添加统计信息
                mean_val = result[kernel_col].mean()
                max_val = result[kernel_col].max()
                ax.axhline(y=mean_val, color='red', linestyle='--', 
                          linewidth=1, alpha=0.5)
                ax.text(0.98, 0.95, f'均值: {mean_val:.4f}\n最大值: {max_val:.4f}', 
                       transform=ax.transAxes, fontsize=8, verticalalignment='top',
                       horizontalalignment='right', 
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
            else:
                # 如果核函数不存在，显示空白
                ax.text(0.5, 0.5, f'{kernel_names[kernel_col]}\n(数据不可用)', 
                       transform=ax.transAxes, fontsize=10, 
                       horizontalalignment='center', verticalalignment='center',
                       style='italic', alpha=0.5)
                ax.set_title(kernel_names[kernel_col], fontsize=11, fontweight='bold', pad=10)
            
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        # 设置最后一个子图的x轴标签和格式
        axes[-1].set_xlabel('日期', fontsize=12, fontweight='bold')
        for ax in axes[-3:]:  # 底部三个子图
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=max(1, len(result) // 20)))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 添加事件信息
        if event_info:
            info_text = []
            if 'event_start_date' in event_info:
                info_text.append(f"开始日期: {event_info['event_start_date']}")
            if 'stock_count' in event_info:
                info_text.append(f"股票数量: {event_info['stock_count']}")
            if 'total_trading_days' in event_info:
                info_text.append(f"交易日数: {event_info['total_trading_days']}")
            
            info_str = " | ".join(info_text)
            fig.suptitle(f'事件核函数时间序列\n{info_str}', fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        # 保存或显示
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f"核函数图表已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_occurrence_distribution(
        intervals: List[float],
        cluster_label: int,
        distribution_result: Optional[Dict] = None,
        output_path: Optional[str] = None,
        figsize: tuple = (10, 6),
        dpi: int = 300,
    ):
        """
        绘制事件间隔时间的分布可视化（A部分）
        
        Parameters
        ----------
        intervals : List[float]
            事件间隔时间列表（天数）
        cluster_label : int
            聚类标签
        distribution_result : Dict, optional
            拟合结果字典（包含lambda、ks_statistic等）
        output_path : str, optional
            输出文件路径，如果为None则显示图表
        figsize : tuple
            图表大小，默认 (10, 6)
        dpi : int
            图表分辨率，默认 300
        """
        if not intervals or len(intervals) < 2:
            print(f"警告: 聚类 {cluster_label} 的事件间隔时间数据不足，无法绘制图表")
            return
        
        intervals_array = np.array(intervals)
        intervals_array = intervals_array[intervals_array > 0]  # 过滤非正数
        
        if len(intervals_array) < 2:
            print(f"警告: 聚类 {cluster_label} 的有效事件间隔时间数据不足，无法绘制图表")
            return
        
        # 确保字体设置生效
        setup_chinese_font()
        
        # 创建图表
        fig, ax = plt.subplots(figsize=figsize)
        
        # 计算合适的bins数量（使用Sturges规则）
        n_bins = int(np.ceil(np.log2(len(intervals_array)) + 1))
        n_bins = max(10, min(n_bins, 30))  # 限制在10-30之间
        
        # 绘制直方图
        n, bins, patches = ax.hist(
            intervals_array,
            bins=n_bins,
            density=True,
            alpha=0.6,
            color='#2E86AB',
            edgecolor='black',
            linewidth=0.5,
            label='观测数据直方图'
        )
        
        # 计算并绘制KDE曲线
        try:
            kde = stats.gaussian_kde(intervals_array)
            x_range = np.linspace(0, intervals_array.max() * 1.2, 200)
            kde_values = kde(x_range)
            ax.plot(x_range, kde_values, 'b-', linewidth=2, label='核密度估计 (KDE)', alpha=0.8)
        except Exception as e:
            print(f"警告: KDE计算失败: {e}")
        
        # 如果提供了拟合结果，绘制指数分布曲线
        if distribution_result and 'error' not in distribution_result:
            try:
                # 从拟合结果获取lambda参数
                # 注意：poisson分布的结果中，mean_interval是平均间隔时间
                # 指数分布的scale = mean_interval
                if 'mean_interval' in distribution_result:
                    scale = distribution_result['mean_interval']
                elif 'lambda' in distribution_result and distribution_result['lambda']:
                    # 如果lambda是年化发生率，需要转换
                    # 但实际拟合时使用的是指数分布，scale = 1/lambda
                    lambda_param = distribution_result['lambda']
                    # 这里需要根据实际拟合逻辑来确定
                    # 从distribution_fitter.py看，poisson类型使用mean_interval作为指数分布的scale
                    scale = distribution_result.get('mean_interval', 1.0 / lambda_param if lambda_param > 0 else 1.0)
                else:
                    scale = np.mean(intervals_array)
                
                if scale > 0:
                    x_range_fit = np.linspace(0, intervals_array.max() * 1.2, 200)
                    expon_pdf = stats.expon.pdf(x_range_fit, scale=scale)
                    ax.plot(x_range_fit, expon_pdf, 'r--', linewidth=2, label='指数分布拟合', alpha=0.8)
                    
                    # 添加参数标注（使用ASCII字符避免乱码）
                    ks_stat = distribution_result.get('ks_statistic')
                    ks_pvalue = distribution_result.get('ks_pvalue')
                    lambda_rate = 1.0 / scale
                    info_text = f'lambda = {lambda_rate:.4f} (1/天)\n'
                    info_text += f'scale = {scale:.2f} 天'
                    if ks_stat is not None and ks_pvalue is not None:
                        info_text += f'\nKS统计量: {ks_stat:.4f}\nKS p值: {ks_pvalue:.4f}'
                    # 参数信息框放在正右方（垂直居中），避免与图例重叠
                    ax.text(1.02, 0.5, info_text, transform=ax.transAxes,
                           fontsize=9, verticalalignment='center', horizontalalignment='left',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                           fontproperties=get_chinese_font(9))
            except Exception as e:
                print(f"警告: 绘制指数分布曲线失败: {e}")
        
        # 添加指数分布数学公式（左上角）
        formula_text = 'PDF:\n'
        formula_text += 'f(x; lambda) = lambda * exp(-lambda * x)\n'
        formula_text += 'x >= 0, lambda > 0'
        ax.text(0.02, 0.98, formula_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', horizontalalignment='left',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
               fontproperties=get_chinese_font(9))
        
        # 设置标签和标题（使用SimHei字体）
        chinese_font = get_chinese_font(12)
        title_font = get_chinese_font(14)
        ax.set_xlabel('事件间隔时间（天）', fontsize=12, fontweight='bold', fontproperties=chinese_font)
        ax.set_ylabel('概率密度', fontsize=12, fontweight='bold', fontproperties=chinese_font)
        ax.set_title(f'聚类 {cluster_label}：事件发生概率分布（事件间隔时间）', 
                     fontsize=14, fontweight='bold', pad=15, fontproperties=title_font)
        
        # 添加图例（使用SimHei字体）
        legend = ax.legend(loc='upper right', fontsize=10)
        for text in legend.get_texts():
            text.set_fontproperties(chinese_font)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 调整布局，为右侧参数信息框留出空间
        plt.tight_layout(rect=[0, 0, 0.95, 1])
        
        # 保存或显示
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            print(f"事件发生分布图表已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_duration_distribution(
        durations: List[int],
        cluster_label: int,
        distribution_result: Optional[Dict] = None,
        output_path: Optional[str] = None,
        figsize: tuple = (10, 6),
        dpi: int = 300,
    ):
        """
        绘制事件持续时间的分布可视化（B部分）
        
        Parameters
        ----------
        durations : List[int]
            持续时间列表（交易日数）
        cluster_label : int
            聚类标签
        distribution_result : Dict, optional
            拟合结果字典（包含最佳分布类型、参数等）
        output_path : str, optional
            输出文件路径，如果为None则显示图表
        figsize : tuple
            图表大小，默认 (10, 6)
        dpi : int
            图表分辨率，默认 300
        """
        if not durations or len(durations) < 3:
            print(f"警告: 聚类 {cluster_label} 的持续时间数据不足，无法绘制图表")
            return
        
        durations_array = np.array(durations, dtype=float)
        durations_array = durations_array[durations_array > 0]  # 过滤非正数
        
        if len(durations_array) < 3:
            print(f"警告: 聚类 {cluster_label} 的有效持续时间数据不足，无法绘制图表")
            return
        
        # 确保字体设置生效
        setup_chinese_font()
        
        # 创建图表
        fig, ax = plt.subplots(figsize=figsize)
        
        # 计算合适的bins数量
        n_bins = int(np.ceil(np.log2(len(durations_array)) + 1))
        n_bins = max(10, min(n_bins, 30))
        
        # 绘制直方图
        n, bins, patches = ax.hist(
            durations_array,
            bins=n_bins,
            density=True,
            alpha=0.6,
            color='#A23B72',
            edgecolor='black',
            linewidth=0.5,
            label='观测数据直方图'
        )
        
        # 计算并绘制KDE曲线
        try:
            kde = stats.gaussian_kde(durations_array)
            x_range = np.linspace(0, durations_array.max() * 1.2, 200)
            kde_values = kde(x_range)
            ax.plot(x_range, kde_values, 'b-', linewidth=2, label='核密度估计 (KDE)', alpha=0.8)
        except Exception as e:
            print(f"警告: KDE计算失败: {e}")
        
        # 如果提供了拟合结果，绘制分布曲线
        best_dist_type = None
        if distribution_result and 'error' not in distribution_result:
            best_dist_type = distribution_result.get('distribution_type')
            all_aic = distribution_result.get('all_aic', {})
            
            x_range_fit = np.linspace(0, durations_array.max() * 1.2, 200)
            
            # 绘制韦伯分布（如果拟合过）
            if 'weibull' in all_aic or best_dist_type == 'weibull':
                try:
                    if 'shape' in distribution_result and 'scale' in distribution_result:
                        shape = distribution_result['shape']
                        scale = distribution_result['scale']
                        weibull_pdf = stats.weibull_min.pdf(x_range_fit, shape, scale=scale)
                        linestyle = '-' if best_dist_type == 'weibull' else ':'
                        linewidth = 2.5 if best_dist_type == 'weibull' else 1.5
                        color = 'green' if best_dist_type == 'weibull' else 'gray'
                        label = '韦伯分布拟合' + (' (最佳)' if best_dist_type == 'weibull' else '')
                        ax.plot(x_range_fit, weibull_pdf, color=color, linestyle=linestyle, 
                               linewidth=linewidth, label=label, alpha=0.8)
                except Exception as e:
                    print(f"警告: 绘制韦伯分布曲线失败: {e}")
            
            # 绘制对数正态分布（如果拟合过）
            if 'lognormal' in all_aic or best_dist_type == 'lognormal':
                try:
                    if 'mu' in distribution_result and 'sigma' in distribution_result:
                        mu = distribution_result['mu']
                        sigma = distribution_result['sigma']
                        # lognorm的参数：s=sigma, scale=exp(mu)
                        lognorm_pdf = stats.lognorm.pdf(x_range_fit, s=sigma, scale=np.exp(mu))
                        linestyle = '-' if best_dist_type == 'lognormal' else ':'
                        linewidth = 2.5 if best_dist_type == 'lognormal' else 1.5
                        color = 'green' if best_dist_type == 'lognormal' else 'gray'
                        label = '对数正态分布拟合' + (' (最佳)' if best_dist_type == 'lognormal' else '')
                        ax.plot(x_range_fit, lognorm_pdf, color=color, linestyle=linestyle,
                               linewidth=linewidth, label=label, alpha=0.8)
                except Exception as e:
                    print(f"警告: 绘制对数正态分布曲线失败: {e}")
            
            # 绘制指数分布（如果拟合过，通常不是最佳）
            if 'exponential' in all_aic or best_dist_type == 'exponential':
                try:
                    if 'scale' in distribution_result:
                        scale = distribution_result['scale']
                        expon_pdf = stats.expon.pdf(x_range_fit, scale=scale)
                        linestyle = '-' if best_dist_type == 'exponential' else ':'
                        linewidth = 2.5 if best_dist_type == 'exponential' else 1.5
                        color = 'green' if best_dist_type == 'exponential' else 'gray'
                        label = '指数分布拟合' + (' (最佳)' if best_dist_type == 'exponential' else '')
                        ax.plot(x_range_fit, expon_pdf, color=color, linestyle=linestyle,
                               linewidth=linewidth, label=label, alpha=0.8)
                except Exception as e:
                    print(f"警告: 绘制指数分布曲线失败: {e}")
            
            # 添加参数标注
            info_text = f'最佳分布: {best_dist_type}\n'
            if 'shape' in distribution_result and 'scale' in distribution_result:
                info_text += f'形状参数: {distribution_result["shape"]:.4f}\n'
                info_text += f'尺度参数: {distribution_result["scale"]:.2f}\n'
            elif 'mu' in distribution_result and 'sigma' in distribution_result:
                info_text += f'μ: {distribution_result["mu"]:.4f}\n'
                info_text += f'σ: {distribution_result["sigma"]:.4f}\n'
            elif 'scale' in distribution_result:
                info_text += f'尺度参数: {distribution_result["scale"]:.2f}\n'
            
            if 'aic' in distribution_result:
                info_text += f'AIC: {distribution_result["aic"]:.2f}\n'
            
            ks_stat = distribution_result.get('ks_statistic')
            ks_pvalue = distribution_result.get('ks_pvalue')
            if ks_stat is not None and ks_pvalue is not None:
                info_text += f'KS统计量: {ks_stat:.4f}\n'
                info_text += f'KS p值: {ks_pvalue:.4f}'
            
            # 参数信息框放在正右方（垂直居中），避免与图例重叠
            ax.text(1.02, 0.5, info_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='center', horizontalalignment='left',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                   fontproperties=get_chinese_font(9))
            
            # 添加分布数学公式（左上角）
            if best_dist_type == 'weibull' and 'shape' in distribution_result and 'scale' in distribution_result:
                # 韦伯分布公式
                formula_text = 'PDF:\n'
                formula_text += 'f(x; k, lambda) = (k/lambda) * (x/lambda)^(k-1)\n'
                formula_text += '        * exp(-(x/lambda)^k)\n'
                formula_text += 'x >= 0, k > 0, lambda > 0'
            elif best_dist_type == 'lognormal' and 'mu' in distribution_result and 'sigma' in distribution_result:
                # 对数正态分布公式
                formula_text = 'PDF:\n'
                formula_text += 'f(x; mu, sigma) = 1/(x*sigma*sqrt(2*pi))\n'
                formula_text += '        * exp(-(ln(x)-mu)^2/(2*sigma^2))\n'
                formula_text += 'x > 0, sigma > 0'
            elif best_dist_type == 'exponential' and 'scale' in distribution_result:
                # 指数分布公式
                formula_text = 'PDF:\n'
                formula_text += 'f(x; lambda) = lambda * exp(-lambda * x)\n'
                formula_text += 'x >= 0, lambda > 0'
            else:
                formula_text = None
            
            if formula_text:
                ax.text(0.02, 0.98, formula_text, transform=ax.transAxes,
                       fontsize=9, verticalalignment='top', horizontalalignment='left',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
                       fontproperties=get_chinese_font(9))
        
        # 设置标签和标题（使用SimHei字体）
        chinese_font = get_chinese_font(12)
        title_font = get_chinese_font(14)
        ax.set_xlabel('事件持续时间（交易日）', fontsize=12, fontweight='bold', fontproperties=chinese_font)
        ax.set_ylabel('概率密度', fontsize=12, fontweight='bold', fontproperties=chinese_font)
        ax.set_title(f'聚类 {cluster_label}：事件持续时间概率分布（影响窗口长度）',
                     fontsize=14, fontweight='bold', pad=15, fontproperties=title_font)
        
        # 添加图例（使用SimHei字体）
        legend = ax.legend(loc='upper right', fontsize=10)
        for text in legend.get_texts():
            text.set_fontproperties(chinese_font)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 调整布局，为右侧参数信息框留出空间
        plt.tight_layout(rect=[0, 0, 0.95, 1])
        
        # 保存或显示
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            print(f"持续时间分布图表已保存至: {output_path}")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_all_distributions(
        cluster_data: Dict[int, Dict],
        distribution_fits: Dict[int, Dict],
        output_dir: str,
        dpi: int = 300,
    ):
        """
        为所有聚类类别生成分布可视化图表（批量可视化）
        
        Parameters
        ----------
        cluster_data : Dict[int, Dict]
            聚类数据字典，格式：
            {
                cluster_id: {
                    'start_dates': [...],
                    'durations': [...],
                    'event_ids': [...]
                }
            }
        distribution_fits : Dict[int, Dict]
            分布拟合结果字典
        output_dir : str
            输出目录
        dpi : int
            图表分辨率，默认 300
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n正在生成分布拟合可视化图表...")
        
        for cluster_id in cluster_data.keys():
            data = cluster_data[cluster_id]
            fits = distribution_fits.get(cluster_id, {})
            
            # A部分：事件发生概率分布可视化
            start_dates = data.get('start_dates', [])
            if len(start_dates) >= 2:
                # 计算事件间隔时间
                sorted_dates = sorted(start_dates)
                intervals = []
                for i in range(1, len(sorted_dates)):
                    delta = sorted_dates[i] - sorted_dates[i - 1]
                    intervals.append(delta.days)
                
                occurrence_dist = fits.get('occurrence_dist')
                output_file = output_path / f"distribution_occurrence_cluster_{cluster_id}.png"
                
                EventVisualizer.plot_occurrence_distribution(
                    intervals=intervals,
                    cluster_label=cluster_id,
                    distribution_result=occurrence_dist,
                    output_path=str(output_file),
                    dpi=dpi,
                )
            else:
                print(f"跳过聚类 {cluster_id} 的事件发生分布可视化（样本数不足）")
            
            # B部分：事件持续时间概率分布可视化
            durations = data.get('durations', [])
            if len(durations) >= 3:
                duration_dist = fits.get('duration_dist')
                output_file = output_path / f"distribution_duration_cluster_{cluster_id}.png"
                
                EventVisualizer.plot_duration_distribution(
                    durations=durations,
                    cluster_label=cluster_id,
                    distribution_result=duration_dist,
                    output_path=str(output_file),
                    dpi=dpi,
                )
            else:
                print(f"跳过聚类 {cluster_id} 的持续时间分布可视化（样本数不足）")
        
        print(f"分布拟合可视化图表已保存至: {output_path}")


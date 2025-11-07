"""波动率模型结果可视化模块"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Any
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from scipy.stats import norm, probplot

# 设置中文字体
def setup_chinese_font():
    """设置中文字体为SimHei"""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.family'] = 'sans-serif'
    try:
        font_manager._load_fontmanager(try_read_cache=False)
    except:
        pass

def get_chinese_font(size=12):
    """获取SimHei字体属性"""
    return font_manager.FontProperties(family='SimHei', size=size)

# 初始化字体设置
setup_chinese_font()


class VolatilityVisualizer:
    """波动率模型结果可视化器"""
    
    def __init__(self, dpi: int = 300):
        """
        初始化可视化器
        
        Parameters
        ----------
        dpi : int, default=300
            图表分辨率
        """
        self.dpi = dpi
    
    def plot_optimization_comparison(
        self,
        optimization_results: Dict[str, Any],
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
    ) -> None:
        """
        绘制优化尝试对比图
        
        Parameters
        ----------
        optimization_results : Dict[str, Any]
            优化结果字典，包含attempts列表
        output_path : Optional[str]
            输出文件路径
        figsize : tuple
            图表大小
        """
        attempts = optimization_results.get('attempts', [])
        if not attempts:
            print("警告: 没有优化尝试数据，跳过对比图")
            return
        
        # 提取数据
        attempt_names = []
        aic_values = []
        bic_values = []
        improvement_aic = []
        improvement_bic = []
        
        for attempt in attempts:
            name = attempt.get('name', 'Unknown')
            description = attempt.get('description', name)
            # 使用描述的前20个字符作为显示名称
            display_name = description[:20] + '...' if len(description) > 20 else description
            attempt_names.append(display_name)
            aic_values.append(attempt.get('aic'))
            bic_values.append(attempt.get('bic'))
            improvement_aic.append(attempt.get('improvement_aic'))
            improvement_bic.append(attempt.get('improvement_bic'))
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=self.dpi)
        fig.suptitle('优化尝试对比分析', fontsize=16, fontweight='bold', y=0.995)
        
        # 1. AIC值对比
        ax1 = axes[0, 0]
        valid_indices = [i for i, v in enumerate(aic_values) if v is not None]
        if valid_indices:
            valid_aic = [aic_values[i] for i in valid_indices]
            valid_names = [attempt_names[i] for i in valid_indices]
            colors = ['#2E86AB' if v < 0 else '#A23B72' for v in valid_aic]
            ax1.barh(range(len(valid_names)), valid_aic, color=colors)
            ax1.set_yticks(range(len(valid_names)))
            ax1.set_yticklabels(valid_names, fontsize=9)
            ax1.set_xlabel('AIC值', fontsize=11, fontweight='bold')
            ax1.set_title('AIC值对比', fontsize=12, fontweight='bold')
            ax1.grid(axis='x', alpha=0.3)
            ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        # 2. BIC值对比
        ax2 = axes[0, 1]
        valid_indices = [i for i, v in enumerate(bic_values) if v is not None]
        if valid_indices:
            valid_bic = [bic_values[i] for i in valid_indices]
            valid_names = [attempt_names[i] for i in valid_indices]
            colors = ['#2E86AB' if v < 0 else '#A23B72' for v in valid_bic]
            ax2.barh(range(len(valid_names)), valid_bic, color=colors)
            ax2.set_yticks(range(len(valid_names)))
            ax2.set_yticklabels(valid_names, fontsize=9)
            ax2.set_xlabel('BIC值', fontsize=11, fontweight='bold')
            ax2.set_title('BIC值对比', fontsize=12, fontweight='bold')
            ax2.grid(axis='x', alpha=0.3)
            ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        # 3. AIC改进幅度
        ax3 = axes[1, 0]
        valid_indices = [i for i, v in enumerate(improvement_aic) if v is not None]
        if valid_indices:
            valid_imp = [improvement_aic[i] for i in valid_indices]
            valid_names = [attempt_names[i] for i in valid_indices]
            colors = ['#06A77D' if v > 0 else '#F18F01' for v in valid_imp]
            ax3.barh(range(len(valid_names)), valid_imp, color=colors)
            ax3.set_yticks(range(len(valid_names)))
            ax3.set_yticklabels(valid_names, fontsize=9)
            ax3.set_xlabel('AIC改进幅度', fontsize=11, fontweight='bold')
            ax3.set_title('AIC改进幅度对比（相对于基准模型）', fontsize=12, fontweight='bold')
            ax3.grid(axis='x', alpha=0.3)
            ax3.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        # 4. BIC改进幅度
        ax4 = axes[1, 1]
        valid_indices = [i for i, v in enumerate(improvement_bic) if v is not None]
        if valid_indices:
            valid_imp = [improvement_bic[i] for i in valid_indices]
            valid_names = [attempt_names[i] for i in valid_indices]
            colors = ['#06A77D' if v > 0 else '#F18F01' for v in valid_imp]
            ax4.barh(range(len(valid_names)), valid_imp, color=colors)
            ax4.set_yticks(range(len(valid_names)))
            ax4.set_yticklabels(valid_names, fontsize=9)
            ax4.set_xlabel('BIC改进幅度', fontsize=11, fontweight='bold')
            ax4.set_title('BIC改进幅度对比（相对于基准模型）', fontsize=12, fontweight='bold')
            ax4.grid(axis='x', alpha=0.3)
            ax4.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            print(f"已保存优化对比图: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_model_parameters(
        self,
        baseline_params: Optional[Dict[str, Any]] = None,
        best_model_params: Optional[Dict[str, Any]] = None,
        best_optimization_params: Optional[Dict[str, Any]] = None,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
    ) -> None:
        """
        绘制模型参数对比图
        
        Parameters
        ----------
        baseline_params : Optional[Dict[str, Any]]
            基准模型参数
        best_model_params : Optional[Dict[str, Any]]
            最佳模型参数
        best_optimization_params : Optional[Dict[str, Any]]
            最优优化尝试参数
        output_path : Optional[str]
            输出文件路径
        figsize : tuple
            图表大小
        """
        # 提取主要GARCH参数
        param_names = ['omega', 'alpha[1]', 'gamma[1]', 'beta[1]', 'nu']
        param_labels = ['omega', 'alpha[1]', 'gamma[1]', 'beta[1]', 'nu']
        
        def extract_param(params_dict, param_name):
            """从参数字典中提取参数值"""
            if params_dict is None:
                return None
            if isinstance(params_dict, dict) and 'params' in params_dict:
                params = params_dict['params']
            else:
                params = params_dict
            
            if isinstance(params, dict):
                return params.get(param_name)
            return None
        
        def extract_std_err(params_dict, param_name):
            """从参数字典中提取标准误"""
            if params_dict is None:
                return None
            if isinstance(params_dict, dict) and 'std_err' in params_dict:
                std_err = params_dict['std_err']
            else:
                return None
            
            if isinstance(std_err, dict):
                return std_err.get(param_name)
            return None
        
        # 收集数据
        models_data = []
        model_names = []
        
        if baseline_params is not None:
            model_names.append('基准模型')
            models_data.append({
                name: extract_param(baseline_params, name) for name in param_names
            })
        
        if best_model_params is not None:
            model_names.append('最佳模型')
            models_data.append({
                name: extract_param(best_model_params, name) for name in param_names
            })
        
        if best_optimization_params is not None:
            model_names.append('最优优化尝试')
            models_data.append({
                name: extract_param(best_optimization_params, name) for name in param_names
            })
        
        if not models_data:
            print("警告: 没有模型参数数据，跳过参数对比图")
            return
        
        # 创建图表
        fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=self.dpi)
        fig.suptitle('模型参数对比', fontsize=16, fontweight='bold', y=0.995)
        axes = axes.flatten()
        
        x = np.arange(len(model_names))
        width = 0.25
        
        for idx, (param_name, param_label) in enumerate(zip(param_names, param_labels)):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            values = []
            std_errs = []
            
            for model_data in models_data:
                val = model_data.get(param_name)
                values.append(val if val is not None else 0)
                # 标准误暂时不显示，因为需要从原始数据中提取
                std_errs.append(0)
            
            bars = ax.bar(x, values, width, alpha=0.8)
            
            # 设置颜色
            colors = ['#2E86AB', '#06A77D', '#F18F01']
            for i, bar in enumerate(bars):
                if i < len(colors):
                    bar.set_color(colors[i % len(colors)])
            
            ax.set_xlabel('模型', fontsize=10, fontweight='bold')
            ax.set_ylabel('参数值', fontsize=10, fontweight='bold')
            ax.set_title(param_label, fontsize=11, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
            ax.grid(axis='y', alpha=0.3)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # 隐藏多余的子图
        for idx in range(len(param_names), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            print(f"已保存参数对比图: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_alternative_comparison(
        self,
        baseline_model: Dict[str, Any],
        alternative_model: Dict[str, Any],
        comparison: Optional[Dict[str, Any]] = None,
        output_path: Optional[str] = None,
        figsize: tuple = (14, 8),
    ) -> None:
        """
        绘制替代方法对比图
        
        Parameters
        ----------
        baseline_model : Dict[str, Any]
            基准模型信息（等权重投资组合）
        alternative_model : Dict[str, Any]
            替代模型信息（绝对收益率投资组合）
        comparison : Optional[Dict[str, Any]]
            对比结果
        output_path : Optional[str]
            输出文件路径
        figsize : tuple
            图表大小
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=self.dpi)
        fig.suptitle('替代投资组合方法对比分析', fontsize=16, fontweight='bold', y=0.995)
        
        # 1. AIC/BIC对比
        ax1 = axes[0, 0]
        models = ['基准模型\n(等权重)', '替代模型\n(绝对收益率)']
        aic_values = [
            baseline_model.get('aic'),
            alternative_model.get('aic'),
        ]
        bic_values = [
            baseline_model.get('bic'),
            alternative_model.get('bic'),
        ]
        
        x = np.arange(len(models))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, aic_values, width, label='AIC', alpha=0.8, color='#2E86AB')
        bars2 = ax1.bar(x + width/2, bic_values, width, label='BIC', alpha=0.8, color='#06A77D')
        
        ax1.set_xlabel('模型', fontsize=11, fontweight='bold')
        ax1.set_ylabel('准则值', fontsize=11, fontweight='bold')
        ax1.set_title('AIC/BIC对比', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, fontsize=10)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. AIC/BIC改进幅度
        ax2 = axes[0, 1]
        if comparison:
            improvement_aic = comparison.get('aic_improvement', 0)
            improvement_bic = comparison.get('bic_improvement', 0)
            
            metrics = ['AIC改进', 'BIC改进']
            improvements = [improvement_aic, improvement_bic]
            colors = ['#06A77D' if imp < 0 else '#F18F01' for imp in improvements]
            
            ax2.barh(metrics, improvements, color=colors, alpha=0.8)
            ax2.set_xlabel('改进幅度', fontsize=11, fontweight='bold')
            ax2.set_title('改进幅度对比', fontsize=12, fontweight='bold')
            ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
            ax2.grid(axis='x', alpha=0.3)
        
        # 3. 主要参数对比（omega, alpha, beta, nu）
        ax3 = axes[1, 0]
        param_names = ['omega', 'alpha[1]', 'beta[1]', 'nu']
        
        def extract_param(params_dict, param_name):
            if params_dict is None:
                return None
            if isinstance(params_dict, dict) and 'params' in params_dict:
                params = params_dict['params']
            else:
                params = params_dict
            if isinstance(params, dict):
                return params.get(param_name)
            return None
        
        baseline_params = baseline_model.get('params')
        alternative_params = alternative_model.get('params')
        
        baseline_vals = [extract_param(baseline_params, name) for name in param_names]
        alternative_vals = [extract_param(alternative_params, name) for name in param_names]
        
        x = np.arange(len(param_names))
        width = 0.35
        
        bars1 = ax3.bar(x - width/2, baseline_vals, width, label='基准模型', alpha=0.8, color='#2E86AB')
        bars2 = ax3.bar(x + width/2, alternative_vals, width, label='替代模型', alpha=0.8, color='#06A77D')
        
        ax3.set_xlabel('参数', fontsize=11, fontweight='bold')
        ax3.set_ylabel('参数值', fontsize=11, fontweight='bold')
        ax3.set_title('主要参数对比', fontsize=12, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(param_names, rotation=45, ha='right', fontsize=9)
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4. 建议文本
        ax4 = axes[1, 1]
        ax4.axis('off')
        if comparison:
            recommendation = comparison.get('recommendation', '无法确定')
            ax4.text(0.1, 0.5, f'模型选择建议:\n\n{recommendation}', 
                    fontsize=12, fontweight='bold', 
                    verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            print(f"已保存替代方法对比图: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_conditional_volatility(
        self,
        conditional_volatility: np.ndarray,
        dates: Optional[pd.Series] = None,
        model_name: str = '模型',
        output_path: Optional[str] = None,
        figsize: tuple = (14, 6),
    ) -> None:
        """
        绘制条件波动率序列图
        
        Parameters
        ----------
        conditional_volatility : np.ndarray
            条件波动率序列
        dates : Optional[pd.Series]
            日期序列
        model_name : str
            模型名称
        output_path : Optional[str]
            输出文件路径
        figsize : tuple
            图表大小
        """
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi)
        
        if dates is not None and len(dates) == len(conditional_volatility):
            dates = pd.to_datetime(dates)
            ax.plot(dates, conditional_volatility, linewidth=1.5, color='#2E86AB', alpha=0.8)
            ax.fill_between(dates, conditional_volatility, alpha=0.3, color='#2E86AB')
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            ax.plot(conditional_volatility, linewidth=1.5, color='#2E86AB', alpha=0.8)
            ax.fill_between(range(len(conditional_volatility)), conditional_volatility, alpha=0.3, color='#2E86AB')
            ax.set_xlabel('观测序号', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('条件波动率', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name} - 条件波动率序列', fontsize=13, fontweight='bold')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            print(f"已保存条件波动率图: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_residuals_diagnostics(
        self,
        standardized_residuals: np.ndarray,
        dates: Optional[pd.Series] = None,
        model_name: str = '模型',
        output_path: Optional[str] = None,
        figsize: tuple = (16, 10),
    ) -> None:
        """
        绘制残差诊断图
        
        Parameters
        ----------
        standardized_residuals : np.ndarray
            标准化残差序列
        dates : Optional[pd.Series]
            日期序列
        model_name : str
            模型名称
        output_path : Optional[str]
            输出文件路径
        figsize : tuple
            图表大小
        """
        # 转换为numpy数组
        standardized_residuals = np.asarray(standardized_residuals)
        
        # 使用2x2布局，只保留时序图、分布图和QQ图
        fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=self.dpi)
        fig.suptitle(f'{model_name} - 残差诊断分析', fontsize=16, fontweight='bold', y=0.995)
        
        # 1. 标准化残差时序图
        ax1 = axes[0, 0]
        if dates is not None and len(dates) == len(standardized_residuals):
            dates = pd.to_datetime(dates)
            # 按时间排序，避免连线乱
            df_temp = pd.DataFrame({
                'date': dates,
                'residual': standardized_residuals
            })
            df_temp = df_temp.sort_values('date')
            dates_sorted = df_temp['date'].values
            residuals_sorted = df_temp['residual'].values
            
            ax1.plot(dates_sorted, residuals_sorted, linewidth=0.8, color='#2E86AB', alpha=0.6, zorder=1)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            # 对于没有日期的情况，使用索引
            ax1.plot(standardized_residuals, linewidth=0.8, color='#2E86AB', alpha=0.6, zorder=1)
            ax1.set_xlabel('观测序号', fontsize=10, fontweight='bold')
        
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1, zorder=2)
        ax1.axhline(y=1.96, color='red', linestyle='--', linewidth=1, alpha=0.7, label='95%置信区间', zorder=2)
        ax1.axhline(y=-1.96, color='red', linestyle='--', linewidth=1, alpha=0.7, zorder=2)
        ax1.set_ylabel('标准化残差', fontsize=10, fontweight='bold')
        ax1.set_title('标准化残差时序图', fontsize=11, fontweight='bold')
        ax1.grid(alpha=0.3, zorder=0)
        ax1.legend(fontsize=8)
        
        # 2. 残差直方图（带正态分布曲线，但不显示标注）
        ax2 = axes[0, 1]
        n, bins, patches = ax2.hist(standardized_residuals, bins=50, density=True, alpha=0.7, 
                                     color='#2E86AB', edgecolor='black', linewidth=0.5)
        # 添加标准正态分布曲线，但不添加legend
        x = np.linspace(standardized_residuals.min(), standardized_residuals.max(), 200)
        y_norm = norm.pdf(x, 0, 1)
        ax2.plot(x, y_norm, 'r-', linewidth=2.5, zorder=3)
        ax2.set_xlabel('标准化残差', fontsize=10, fontweight='bold')
        ax2.set_ylabel('密度', fontsize=10, fontweight='bold')
        ax2.set_title('标准化残差分布', fontsize=11, fontweight='bold')
        ax2.grid(alpha=0.3, zorder=0)
        
        # 3. Q-Q图
        ax3 = axes[1, 0]
        try:
            probplot(standardized_residuals, dist=norm, plot=ax3)
            ax3.get_lines()[0].set_markerfacecolor('#2E86AB')
            ax3.get_lines()[0].set_markeredgecolor('#2E86AB')
            ax3.get_lines()[0].set_alpha(0.6)
            ax3.get_lines()[0].set_markersize(4)
            ax3.get_lines()[1].set_color('red')
            ax3.get_lines()[1].set_linewidth(2)
            ax3.set_title('Q-Q图（正态性检验）', fontsize=11, fontweight='bold')
            ax3.grid(alpha=0.3)
        except Exception as e:
            ax3.text(0.5, 0.5, f'无法绘制Q-Q图: {e}', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=10)
            ax3.set_title('Q-Q图（正态性检验）', fontsize=11, fontweight='bold')
        
        # 4. 空白子图（保持布局一致性）
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            print(f"已保存残差诊断图: {output_path}")
        else:
            plt.show()
        
        plt.close()


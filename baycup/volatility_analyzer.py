"""波动率分析主程序模块"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from .panel_data_builder import PanelDataBuilder
from .gjr_garch_model import GJRGARCHModel
from .volatility_optimizer import VolatilityOptimizer
from .volatility_visualizer import VolatilityVisualizer


class VolatilityAnalyzer:
    """波动率分析器"""
    
    def __init__(
        self,
        data_loader=None,
        panel_builder: Optional[PanelDataBuilder] = None,
    ):
        """
        初始化波动率分析器
        
        Parameters
        ----------
        data_loader
            数据加载器
        panel_builder : Optional[PanelDataBuilder]
            面板数据构建器，如果为None则创建默认实例
        """
        self.panel_builder = panel_builder or PanelDataBuilder(data_loader=data_loader)
    
    def fit_alternative_models_for_clusters_1_2(
        self,
        cluster_label: int,
        panel_data: pd.DataFrame,
        events_json_path: str,
        clustering_results_path: str,
        events_dir: str,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        针对事件簇1和2进行替代建模（使用绝对收益率投资组合）
        
        该方法会：
        1. 使用绝对收益率投资组合重新构建面板数据
        2. 对绝对收益率序列进行中心化处理（按Event_ID分组去均值）
           - 簇1强制要求：center_absolute_returns=True, demean_groupby_column='Event_ID'
           - 满足GARCH模型对残差均值为零的要求（建模.md 596-597行）
        3. 验证中心化处理结果（每个Event_ID分组的均值应接近0）
        4. 使用GJR-GARCH-JD模型对中心化后的绝对收益率序列建模
        5. 返回替代模型结果
        
        Parameters
        ----------
        cluster_label : int
            事件簇标签（1或2）
        panel_data : pd.DataFrame
            原始面板数据（等权重投资组合）
        events_json_path : str
            events.json文件路径
        clustering_results_path : str
            聚类结果CSV文件路径
        events_dir : str
            第一问结果目录路径
        market_structure_code : str, default="5"
            日市场规模统计口径编码
        interbank_maturity : str, default="1d"
            银行间拆借期限类别
        start_date : Optional[str]
            开始日期（用于加载市场数据）
        end_date : Optional[str]
            结束日期（用于加载市场数据）
        
        Returns
        -------
        Dict[str, Any]
            替代模型结果：
            - model: 模型对象
            - result: 拟合结果对象
            - params: 模型参数
            - aic: AIC值
            - bic: BIC值
        """
        print(f"  为事件簇{cluster_label}构建绝对收益率投资组合面板数据...")
        
        # 重新构建绝对收益率投资组合面板数据
        # 簇1强制要求：center_absolute_returns=True, demean_groupby_column='Event_ID'
        try:
            alternative_panel_data = self.panel_builder.build_panel_data(
                events_json_path=events_json_path,
                clustering_results_path=clustering_results_path,
                events_dir=events_dir,
                market_structure_code=market_structure_code,
                interbank_maturity=interbank_maturity,
                start_date=start_date,
                end_date=end_date,
                portfolio_type='absolute_return',
                center_absolute_returns=True,  # 簇1强制要求
                demean_groupby_column='Event_ID',  # 簇1强制要求
                preserve_original_returns=True,  # 保留原始序列便于对比
            )
            
            # 只获取当前簇的数据
            if cluster_label not in alternative_panel_data:
                raise ValueError(f"未找到事件簇{cluster_label}的绝对收益率面板数据")
            
            alt_panel = alternative_panel_data[cluster_label]
            
            # 验证中心化处理是否已应用
            # 检查每个Event_ID分组的均值是否接近0
            print(f"  验证中心化处理结果...")
            for event_id in alt_panel['Event_ID'].unique():
                event_data = alt_panel[alt_panel['Event_ID'] == event_id]
                event_mean = event_data['Portfolio_Return'].mean()
                if abs(event_mean) > 1e-10:
                    print(f"    警告: 事件 {event_id} 中心化后均值不为0: {event_mean:.2e}")
                # else: 验证通过，不输出日志避免过多输出
            
            # 检查是否保留了原始序列
            if 'Portfolio_Return_Original' in alt_panel.columns:
                print(f"  已保留原始序列到Portfolio_Return_Original列，便于对比分析")
            
        except Exception as e:
            print(f"  警告: 构建绝对收益率面板数据失败: {e}")
            return {
                'error': str(e),
                'model': None,
                'result': None,
                'params': None,
                'aic': None,
                'bic': None,
            }
        
        # 准备数据（使用中心化后的序列）
        returns = alt_panel['Portfolio_Return'].copy()
        returns.index = range(len(returns))
        
        jump_dummy = alt_panel['JumpDummy'].copy()
        jump_dummy.index = range(len(jump_dummy))
        
        # 估计基准模型（GJR-GARCH-JD）
        print(f"  估计替代模型（绝对收益率投资组合的GJR-GARCH-JD）...")
        try:
            model_alternative = GJRGARCHModel()
            result_alternative = model_alternative.fit(returns, jump_dummy=jump_dummy)
            
            # 提取AIC和BIC
            aic_value = None
            bic_value = None
            try:
                if hasattr(result_alternative, 'aic'):
                    aic_value = result_alternative.aic
                if hasattr(result_alternative, 'bic'):
                    bic_value = result_alternative.bic
            except Exception as e:
                print(f"    警告: 无法提取替代模型的AIC/BIC: {e}")
            
            # 如果AIC/BIC为None，尝试直接访问属性
            if aic_value is None:
                try:
                    aic_value = getattr(result_alternative, 'aic', None)
                except:
                    pass
            if bic_value is None:
                try:
                    bic_value = getattr(result_alternative, 'bic', None)
                except:
                    pass
            
            alternative_info = {
                'model': model_alternative,
                'result': result_alternative,
                'params': model_alternative.get_model_params(),
                'aic': aic_value,
                'bic': bic_value,
                'panel_data': alt_panel,  # 保存替代面板数据用于对比
            }
            
            if aic_value is not None and bic_value is not None:
                print(f"    替代模型: AIC={aic_value:.2f}, BIC={bic_value:.2f}")
            else:
                print(f"    警告: 替代模型拟合成功但AIC/BIC不可用 (aic={aic_value}, bic={bic_value})")
            
            return alternative_info
            
        except Exception as e:
            print(f"  警告: 替代模型拟合失败: {e}")
            return {
                'error': str(e),
                'model': None,
                'result': None,
                'params': None,
                'aic': None,
                'bic': None,
                'panel_data': alt_panel if 'alt_panel' in locals() else None,
            }
    
    def fit_models_by_cluster(
        self,
        panel_data_by_cluster: Dict[int, pd.DataFrame],
        x_factor_candidates: Optional[Dict[str, List[str]]] = None,
        criterion: str = 'aic',
        enable_optimization: bool = True,
        features_csv_path: Optional[str] = None,
        events_dir: Optional[str] = None,
        enable_alternative_approach: bool = True,
        events_json_path: Optional[str] = None,
        clustering_results_path: Optional[str] = None,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
    ) -> Dict[int, Dict[str, Any]]:
        """
        为每个聚类类别分别估计模型
        
        对每个聚类类别：
        1. 筛选该类别的数据
        2. 估计基准模型（GJR-GARCH-JD）
        3. 估计扩展模型（GJR-GARCH-X，引入X因子）
        4. 模型比较（AIC/BIC）
        5. 应用优化策略（如果启用）
        
        Parameters
        ----------
        panel_data_by_cluster : Dict[int, pd.DataFrame]
            按聚类类别组织的面板数据字典
        x_factor_candidates : Optional[Dict[str, List[str]]]
            候选X因子组合，键为组合名称，值为因子列名列表
            如果为None，则使用默认的因子组合
        criterion : str, default='aic'
            模型选择准则：'aic' 或 'bic'
        enable_optimization : bool, default=True
            是否启用第十节优化策略
        features_csv_path : Optional[str]
            特征矩阵CSV文件路径（用于加载全局特征）
        events_dir : Optional[str]
            事件结果目录路径（用于加载全局特征）
        enable_alternative_approach : bool, default=True
            是否启用第十一章节的替代投资组合方法（仅针对事件簇1和2）
        events_json_path : Optional[str]
            事件定义JSON文件路径（用于替代方法重新构建面板数据）
        clustering_results_path : Optional[str]
            聚类结果CSV文件路径（用于替代方法重新构建面板数据）
        market_structure_code : str, default="5"
            日市场规模统计口径编码（用于替代方法）
        interbank_maturity : str, default="1d"
            银行间拆借期限类别（用于替代方法）
        
        Returns
        -------
        Dict[int, Dict[str, Any]]
            每个聚类类别的模型结果：
            - baseline_model: 基准模型结果
            - extended_models: 扩展模型结果
            - best_model: 最优模型信息
            - optimization: 优化结果（如果启用优化）
            - alternative_approach: 替代方法结果（如果启用且是簇1或2）
        """
        results_by_cluster = {}
        
        # 加载全局特征（如果需要优化）
        global_features = None
        if enable_optimization:
            # 获取所有事件ID
            all_event_ids = []
            for panel_data in panel_data_by_cluster.values():
                if 'Event_ID' in panel_data.columns:
                    all_event_ids.extend(panel_data['Event_ID'].unique().tolist())
            all_event_ids = list(set(all_event_ids))
            
            if all_event_ids:
                try:
                    global_features = self.panel_builder.load_global_features(
                        features_csv_path=features_csv_path,
                        events_dir=events_dir,
                        event_ids=all_event_ids,
                    )
                except Exception as e:
                    print(f"警告: 加载全局特征失败: {e}，优化功能可能受限")
        
        # 创建优化器
        optimizer = VolatilityOptimizer(self.panel_builder) if enable_optimization else None
        
        for cluster_label, panel_data in panel_data_by_cluster.items():
            print(f"\n正在处理聚类类别 {cluster_label}...")
            print(f"  数据行数: {len(panel_data)}")
            
            # 准备数据
            returns = panel_data['Portfolio_Return'].copy()
            returns.index = range(len(returns))  # 使用连续索引
            
            jump_dummy = panel_data['JumpDummy'].copy()
            jump_dummy.index = range(len(jump_dummy))
            
            # 准备X因子候选组合
            if x_factor_candidates is None:
                # 默认因子组合
                x_factor_candidates = self._get_default_x_factor_candidates(panel_data)
            
            # 构建候选X因子DataFrame字典
            x_vars_dict = {}
            for model_name, factor_cols in x_factor_candidates.items():
                # 检查因子列是否存在
                available_cols = [col for col in factor_cols if col in panel_data.columns]
                if available_cols:
                    x_vars_df = panel_data[available_cols].copy()
                    x_vars_df.index = range(len(x_vars_df))
                    x_vars_dict[model_name] = x_vars_df
                else:
                    print(f"  警告: 模型 {model_name} 的所有因子列都不存在，跳过")
            
            try:
                # 1. 估计基准模型
                print(f"  估计基准模型（GJR-GARCH-JD）...")
                model_baseline = GJRGARCHModel()
                result_baseline = model_baseline.fit(returns)
                
                # 安全地提取AIC和BIC
                aic_value = None
                bic_value = None
                try:
                    if hasattr(result_baseline, 'aic'):
                        aic_value = result_baseline.aic
                    if hasattr(result_baseline, 'bic'):
                        bic_value = result_baseline.bic
                except Exception as e:
                    print(f"    警告: 无法提取基准模型的AIC/BIC: {e}")
                
                # 如果AIC/BIC为None，尝试直接访问属性
                if aic_value is None:
                    try:
                        aic_value = getattr(result_baseline, 'aic', None)
                    except:
                        pass
                if bic_value is None:
                    try:
                        bic_value = getattr(result_baseline, 'bic', None)
                    except:
                        pass
                
                baseline_info = {
                    'model': model_baseline,
                    'result': result_baseline,
                    'params': model_baseline.get_model_params(),
                    'aic': aic_value,
                    'bic': bic_value,
                }
                
                if aic_value is not None and bic_value is not None:
                    print(f"    基准模型: AIC={aic_value:.2f}, BIC={bic_value:.2f}")
                else:
                    print(f"    警告: 基准模型拟合成功但AIC/BIC不可用 (aic={aic_value}, bic={bic_value})")
                
                # 2. 估计扩展模型
                print(f"  估计扩展模型（GJR-GARCH-X）...")
                extended_models = {}
                
                for model_name, x_vars_df in x_vars_dict.items():
                    try:
                        model_extended = GJRGARCHModel()
                        result_extended = model_extended.fit_with_variance_exog(
                            returns,
                            jump_dummy=jump_dummy,
                            x_vars=x_vars_df,
                        )
                        
                        # 安全地提取AIC和BIC
                        try:
                            aic_value = result_extended.aic if hasattr(result_extended, 'aic') else None
                            bic_value = result_extended.bic if hasattr(result_extended, 'bic') else None
                        except Exception as e:
                            print(f"    警告: 无法提取模型 {model_name} 的AIC/BIC: {e}")
                            aic_value = None
                            bic_value = None
                        
                        if aic_value is not None and bic_value is not None:
                            extended_models[model_name] = {
                                'model': model_extended,
                                'result': result_extended,
                                'params': model_extended.get_model_params(),
                                'aic': aic_value,
                                'bic': bic_value,
                                'x_vars': list(x_vars_df.columns),
                            }
                            print(f"    模型 {model_name}: AIC={aic_value:.2f}, BIC={bic_value:.2f}")
                        else:
                            print(f"    警告: 模型 {model_name} 拟合成功但AIC/BIC不可用，跳过")
                    except Exception as e:
                        print(f"    警告: 模型 {model_name} 拟合失败: {e}")
                
                # 3. 模型比较和选择
                all_models = {}
                
                # 只添加基准模型如果它有有效的AIC/BIC
                if baseline_info['aic'] is not None and baseline_info['bic'] is not None:
                    if isinstance(baseline_info['aic'], (int, float)) and not np.isnan(baseline_info['aic']):
                        all_models['baseline'] = baseline_info
                
                # 添加所有扩展模型
                all_models.update(extended_models)
                
                # 选择最优模型（只考虑成功拟合的模型）
                # 注意：字典中的键是小写（'aic', 'bic'）
                criterion_col = criterion.lower()  # 确保使用小写
                
                valid_models = {}
                for k, v in all_models.items():
                    if v is None:
                        continue
                    if criterion_col not in v:
                        continue
                    criterion_val = v[criterion_col]
                    if criterion_val is None:
                        continue
                    if not isinstance(criterion_val, (int, float)):
                        continue
                    if np.isnan(criterion_val):
                        continue
                    valid_models[k] = v
                
                if not valid_models:
                    # 如果所有模型都失败，至少尝试使用基准模型（即使AIC/BIC不可用）
                    if baseline_info.get('result') is not None:
                        print(f"  警告: 所有模型的AIC/BIC不可用，使用基准模型作为默认选择")
                        best_model_name = 'baseline'
                        best_model_info = {
                            'model_name': best_model_name,
                            'model': baseline_info['model'],
                            'result': baseline_info['result'],
                            'params': baseline_info['params'],
                            'aic': baseline_info.get('aic'),
                            'bic': baseline_info.get('bic'),
                        }
                    else:
                        raise ValueError("没有成功拟合的模型")
                else:
                    # 使用小写键获取criterion值进行比较
                    best_model_name = min(valid_models.keys(), key=lambda k: valid_models[k][criterion_col])
                    best_model_info = valid_models[best_model_name].copy()
                    best_model_info['model_name'] = best_model_name
                
                # 4. 应用优化策略（如果启用）
                optimization_results = None
                if enable_optimization and optimizer is not None:
                    try:
                        print(f"  应用优化策略（事件簇{cluster_label}）...")
                        
                        # 获取事件簇类别（从panel_data的Cluster_Label获取，应该是统一的）
                        cluster_label_from_data = panel_data['Cluster_Label'].iloc[0] if 'Cluster_Label' in panel_data.columns else cluster_label
                        
                        optimization_results = optimizer.apply_optimization(
                            panel_data=panel_data,
                            returns=returns,
                            jump_dummy=jump_dummy,
                            cluster_label=int(cluster_label_from_data),
                            global_features=global_features,
                            baseline_aic=baseline_info.get('aic'),
                            baseline_bic=baseline_info.get('bic'),
                        )
                        
                    except Exception as e:
                        print(f"  警告: 优化策略应用失败: {e}")
                        optimization_results = {'error': str(e)}
                
                results_by_cluster[cluster_label] = {
                    'baseline_model': baseline_info,
                    'extended_models': extended_models,
                    'best_model': best_model_info,
                    'all_models': all_models,
                }
                
                if optimization_results is not None:
                    results_by_cluster[cluster_label]['optimization'] = optimization_results
                
                # 5. 应用替代方法（如果启用且是簇1或2）
                alternative_results = None
                if enable_alternative_approach and cluster_label in [1, 2]:
                    if events_json_path and clustering_results_path:
                        try:
                            print(f"  应用替代投资组合方法（事件簇{cluster_label}）...")
                            alternative_results = self.fit_alternative_models_for_clusters_1_2(
                                cluster_label=cluster_label,
                                panel_data=panel_data,
                                events_json_path=events_json_path,
                                clustering_results_path=clustering_results_path,
                                events_dir=events_dir,
                                market_structure_code=market_structure_code,
                                interbank_maturity=interbank_maturity,
                            )
                        except Exception as e:
                            print(f"  警告: 替代方法应用失败: {e}")
                            alternative_results = {'error': str(e)}
                    else:
                        print(f"  警告: 启用替代方法需要提供events_json_path和clustering_results_path")
                
                if alternative_results is not None:
                    # 进行模型对比分析
                    if 'error' not in alternative_results:
                        comparison = self._compare_models(
                            baseline_model=baseline_info,
                            alternative_model=alternative_results,
                            criterion=criterion,
                        )
                        alternative_results['comparison'] = comparison
                        results_by_cluster[cluster_label]['alternative_approach'] = alternative_results
                        
                        # 打印对比结果
                        if comparison:
                            print(f"  模型对比结果:")
                            if 'aic_improvement' in comparison:
                                print(f"    AIC改进: {comparison['aic_improvement']:.2f}")
                            if 'bic_improvement' in comparison:
                                print(f"    BIC改进: {comparison['bic_improvement']:.2f}")
                            if 'recommendation' in comparison:
                                print(f"    建议: {comparison['recommendation']}")
                    else:
                        results_by_cluster[cluster_label]['alternative_approach'] = alternative_results
                
                print(f"  最优模型: {best_model_name} ({criterion_col}={best_model_info[criterion_col]:.2f})")
                
            except Exception as e:
                print(f"  错误: 聚类类别 {cluster_label} 的模型估计失败: {e}")
                results_by_cluster[cluster_label] = {
                    'error': str(e),
                }
        
        return results_by_cluster
    
    @staticmethod
    def _get_default_x_factor_candidates(panel_data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        获取默认的X因子候选组合
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据
        
        Returns
        -------
        Dict[str, List[str]]
            候选X因子组合
        """
        candidates = {}
        
        # 检查可用的因子列
        event_features = ['Event_Intensity', 'Kernel_0', 'Kernel_1', 'Kernel_2', 'Kernel_3', 'Kernel_4', 'Kernel_5']
        market_indicators = ['AvgPE', 'TurnoverRate1', 'PanicEmotion']
        
        available_event_features = [col for col in event_features if col in panel_data.columns]
        available_market_indicators = [col for col in market_indicators if col in panel_data.columns]
        
        # 组合1：仅事件强度
        if 'Event_Intensity' in available_event_features:
            candidates['event_intensity'] = ['Event_Intensity']
        
        # 组合2：事件核函数
        if available_event_features:
            candidates['event_kernels'] = available_event_features
        
        # 组合3：仅市场指标
        if available_market_indicators:
            candidates['market_indicators'] = available_market_indicators
        
        # 组合4：事件特征 + 市场指标
        if available_event_features and available_market_indicators:
            candidates['event_and_market'] = available_event_features + available_market_indicators
        
        # 组合5：核心事件特征 + 核心市场指标
        core_event = [col for col in ['Event_Intensity', 'Kernel_0', 'Kernel_1'] if col in available_event_features]
        core_market = [col for col in ['AvgPE', 'PanicEmotion'] if col in available_market_indicators]
        if core_event and core_market:
            candidates['core_features'] = core_event + core_market
        
        return candidates
    
    @staticmethod
    def _compare_models(
        baseline_model: Dict[str, Any],
        alternative_model: Dict[str, Any],
        criterion: str = 'aic',
    ) -> Dict[str, Any]:
        """
        对比基准模型和替代模型
        
        Parameters
        ----------
        baseline_model : Dict[str, Any]
            基准模型结果（等权重投资组合）
        alternative_model : Dict[str, Any]
            替代模型结果（绝对收益率投资组合）
        criterion : str, default='aic'
            对比准则：'aic' 或 'bic'
        
        Returns
        -------
        Dict[str, Any]
            对比结果：
            - aic_improvement: AIC改进幅度（替代模型 - 基准模型，负值表示改进）
            - bic_improvement: BIC改进幅度（替代模型 - 基准模型，负值表示改进）
            - aic_improvement_pct: AIC改进百分比
            - bic_improvement_pct: BIC改进百分比
            - recommendation: 模型选择建议
        """
        comparison = {}
        
        # AIC对比
        baseline_aic = baseline_model.get('aic')
        alternative_aic = alternative_model.get('aic')
        
        if baseline_aic is not None and alternative_aic is not None:
            aic_improvement = alternative_aic - baseline_aic
            comparison['aic_improvement'] = aic_improvement
            if baseline_aic != 0:
                comparison['aic_improvement_pct'] = (aic_improvement / abs(baseline_aic)) * 100
            else:
                comparison['aic_improvement_pct'] = None
        
        # BIC对比
        baseline_bic = baseline_model.get('bic')
        alternative_bic = alternative_model.get('bic')
        
        if baseline_bic is not None and alternative_bic is not None:
            bic_improvement = alternative_bic - baseline_bic
            comparison['bic_improvement'] = bic_improvement
            if baseline_bic != 0:
                comparison['bic_improvement_pct'] = (bic_improvement / abs(baseline_bic)) * 100
            else:
                comparison['bic_improvement_pct'] = None
        
        # 生成建议
        if criterion == 'aic' and 'aic_improvement' in comparison:
            if comparison['aic_improvement'] < 0:
                comparison['recommendation'] = '替代模型（绝对收益率投资组合）更优'
            elif comparison['aic_improvement'] > 0:
                comparison['recommendation'] = '基准模型（等权重投资组合）更优'
            else:
                comparison['recommendation'] = '两个模型表现相当'
        elif criterion == 'bic' and 'bic_improvement' in comparison:
            if comparison['bic_improvement'] < 0:
                comparison['recommendation'] = '替代模型（绝对收益率投资组合）更优'
            elif comparison['bic_improvement'] > 0:
                comparison['recommendation'] = '基准模型（等权重投资组合）更优'
            else:
                comparison['recommendation'] = '两个模型表现相当'
        else:
            comparison['recommendation'] = '无法确定（缺少AIC/BIC值）'
        
        # 参数对比（可选）
        baseline_params_raw = baseline_model.get('params', {})
        alternative_params_raw = alternative_model.get('params', {})
        
        # 处理get_model_params()返回的嵌套字典结构
        # 如果params是一个包含'params'键的字典（即get_model_params()的返回值），
        # 则提取实际的参数值字典
        if isinstance(baseline_params_raw, dict) and 'params' in baseline_params_raw:
            baseline_params = baseline_params_raw.get('params', {})
        else:
            baseline_params = baseline_params_raw
        
        if isinstance(alternative_params_raw, dict) and 'params' in alternative_params_raw:
            alternative_params = alternative_params_raw.get('params', {})
        else:
            alternative_params = alternative_params_raw
        
        if baseline_params and alternative_params and isinstance(baseline_params, dict) and isinstance(alternative_params, dict):
            param_comparison = {}
            for key in set(list(baseline_params.keys()) + list(alternative_params.keys())):
                if key in baseline_params and key in alternative_params:
                    baseline_val = baseline_params[key]
                    alternative_val = alternative_params[key]
                    
                    # 只对比数值类型的参数
                    if isinstance(baseline_val, (int, float)) and isinstance(alternative_val, (int, float)):
                        param_comparison[key] = {
                            'baseline': baseline_val,
                            'alternative': alternative_val,
                            'difference': alternative_val - baseline_val,
                        }
            if param_comparison:
                comparison['param_comparison'] = param_comparison
        
        return comparison
    
    def _save_model_sequences(
        self,
        output_path: Path,
        cluster_label: int,
        results: Dict[str, Any],
        panel_data: Optional[pd.DataFrame] = None,
    ):
        """
        保存模型的条件波动率和标准化残差序列到CSV文件
        
        Parameters
        ----------
        output_path : Path
            输出目录路径
        cluster_label : int
            聚类标签
        results : Dict[str, Any]
            模型结果字典
        panel_data : Optional[pd.DataFrame]
            面板数据（用于获取日期索引）
        """
        sequences_dir = output_path / "sequences" / f"cluster_{cluster_label}"
        sequences_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存基准模型序列
        if 'baseline_model' in results and 'model' in results['baseline_model']:
            try:
                model = results['baseline_model']['model']
                if model is not None and hasattr(model, 'model_result') and model.model_result is not None:
                    cond_vol = model.model_result.conditional_volatility
                    std_resid = model.model_result.std_resid
                    
                    seq_df = pd.DataFrame({
                        'conditional_volatility': cond_vol,
                        'standardized_residuals': std_resid,
                    })
                    
                    # 如果有面板数据，添加日期列
                    if panel_data is not None and 'Date' in panel_data.columns:
                        seq_df['Date'] = panel_data['Date'].values[:len(seq_df)]
                    
                    seq_file = sequences_dir / "baseline_sequences.csv"
                    seq_df.to_csv(seq_file, index=False, encoding='utf-8-sig')
            except Exception as e:
                print(f"  警告: 无法保存基准模型序列: {e}")
        
        # 保存最佳模型序列
        if 'best_model' in results and 'model' in results['best_model']:
            try:
                model = results['best_model']['model']
                if model is not None and hasattr(model, 'model_result') and model.model_result is not None:
                    cond_vol = model.model_result.conditional_volatility
                    std_resid = model.model_result.std_resid
                    
                    seq_df = pd.DataFrame({
                        'conditional_volatility': cond_vol,
                        'standardized_residuals': std_resid,
                    })
                    
                    if panel_data is not None and 'Date' in panel_data.columns:
                        seq_df['Date'] = panel_data['Date'].values[:len(seq_df)]
                    
                    seq_file = sequences_dir / "best_model_sequences.csv"
                    seq_df.to_csv(seq_file, index=False, encoding='utf-8-sig')
            except Exception as e:
                print(f"  警告: 无法保存最佳模型序列: {e}")
        
        # 保存最优优化尝试序列
        if 'optimization' in results and results['optimization'] is not None:
            opt_results = results['optimization']
            if 'error' not in opt_results and 'best_attempt' in opt_results:
                best_attempt_name = opt_results['best_attempt']
                best_attempt_obj = next(
                    (a for a in opt_results.get('attempts', []) if a.get('name') == best_attempt_name),
                    None
                )
                if best_attempt_obj and 'model' in best_attempt_obj:
                    try:
                        model = best_attempt_obj['model']
                        if model is not None and hasattr(model, 'model_result') and model.model_result is not None:
                            cond_vol = model.model_result.conditional_volatility
                            std_resid = model.model_result.std_resid
                            
                            seq_df = pd.DataFrame({
                                'conditional_volatility': cond_vol,
                                'standardized_residuals': std_resid,
                            })
                            
                            if panel_data is not None and 'Date' in panel_data.columns:
                                seq_df['Date'] = panel_data['Date'].values[:len(seq_df)]
                            
                            seq_file = sequences_dir / f"best_optimization_{best_attempt_name}_sequences.csv"
                            seq_df.to_csv(seq_file, index=False, encoding='utf-8-sig')
                    except Exception as e:
                        print(f"  警告: 无法保存最优优化尝试序列: {e}")
        
        # 保存替代方法序列（如果存在）
        if 'alternative_approach' in results and results['alternative_approach'] is not None:
            alt_results = results['alternative_approach']
            if 'error' not in alt_results and 'model' in alt_results:
                try:
                    model = alt_results['model']
                    if model is not None and hasattr(model, 'model_result') and model.model_result is not None:
                        cond_vol = model.model_result.conditional_volatility
                        std_resid = model.model_result.std_resid
                        
                        seq_df = pd.DataFrame({
                            'conditional_volatility': cond_vol,
                            'standardized_residuals': std_resid,
                        })
                        
                        # 使用替代方法的面板数据（如果有）
                        alt_panel = alt_results.get('panel_data')
                        if alt_panel is not None and 'Date' in alt_panel.columns:
                            seq_df['Date'] = alt_panel['Date'].values[:len(seq_df)]
                        elif panel_data is not None and 'Date' in panel_data.columns:
                            seq_df['Date'] = panel_data['Date'].values[:len(seq_df)]
                        
                        seq_file = sequences_dir / "alternative_approach_sequences.csv"
                        seq_df.to_csv(seq_file, index=False, encoding='utf-8-sig')
                except Exception as e:
                    print(f"  警告: 无法保存替代方法序列: {e}")
    
    def _generate_visualizations(
        self,
        output_path: Path,
        cluster_label: int,
        results: Dict[str, Any],
        panel_data: Optional[pd.DataFrame] = None,
    ):
        """
        生成可视化图表
        
        Parameters
        ----------
        output_path : Path
            输出目录路径
        cluster_label : int
            聚类标签
        results : Dict[str, Any]
            模型结果字典
        panel_data : Optional[pd.DataFrame]
            面板数据（用于获取日期索引）
        """
        plots_dir = output_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        visualizer = VolatilityVisualizer()
        
        # 1. 优化尝试对比图（如果有优化结果）
        if 'optimization' in results and results['optimization'] is not None:
            opt_results = results['optimization']
            if 'error' not in opt_results:
                try:
                    plot_path = plots_dir / f"cluster_{cluster_label}_optimization_comparison.png"
                    visualizer.plot_optimization_comparison(
                        optimization_results=opt_results,
                        output_path=str(plot_path),
                    )
                except Exception as e:
                    print(f"  警告: 无法生成优化对比图: {e}")
        
        # 2. 模型参数对比图
        try:
            baseline_params = results.get('baseline_model', {}).get('params')
            best_model_params = results.get('best_model', {}).get('params')
            best_optimization_params = None
            
            if 'optimization' in results and results['optimization'] is not None:
                opt_results = results['optimization']
                if 'error' not in opt_results and 'best_attempt_params' in opt_results:
                    best_optimization_params = opt_results['best_attempt_params']
            
            if baseline_params or best_model_params or best_optimization_params:
                plot_path = plots_dir / f"cluster_{cluster_label}_parameters_comparison.png"
                visualizer.plot_model_parameters(
                    baseline_params=baseline_params,
                    best_model_params=best_model_params,
                    best_optimization_params=best_optimization_params,
                    output_path=str(plot_path),
                )
        except Exception as e:
            print(f"  警告: 无法生成参数对比图: {e}")
        
        # 3. 替代方法对比图（仅聚类1和2）
        if cluster_label in [1, 2] and 'alternative_approach' in results:
            alt_results = results['alternative_approach']
            if 'error' not in alt_results:
                try:
                    baseline_model_info = {
                        'aic': results.get('baseline_model', {}).get('aic'),
                        'bic': results.get('baseline_model', {}).get('bic'),
                        'params': results.get('baseline_model', {}).get('params'),
                    }
                    alternative_model_info = {
                        'aic': alt_results.get('aic'),
                        'bic': alt_results.get('bic'),
                        'params': alt_results.get('params'),
                    }
                    comparison = alt_results.get('comparison', {})
                    
                    plot_path = plots_dir / f"cluster_{cluster_label}_alternative_comparison.png"
                    visualizer.plot_alternative_comparison(
                        baseline_model=baseline_model_info,
                        alternative_model=alternative_model_info,
                        comparison=comparison,
                        output_path=str(plot_path),
                    )
                except Exception as e:
                    print(f"  警告: 无法生成替代方法对比图: {e}")
        
        # 4. 条件波动率序列图（使用最佳模型）
        try:
            best_model = results.get('best_model', {})
            if 'model' in best_model and best_model['model'] is not None:
                model = best_model['model']
                if hasattr(model, 'model_result') and model.model_result is not None:
                    cond_vol = model.model_result.conditional_volatility
                    dates = None
                    if panel_data is not None and 'Date' in panel_data.columns:
                        dates = panel_data['Date']
                    
                    plot_path = plots_dir / f"cluster_{cluster_label}_conditional_volatility.png"
                    visualizer.plot_conditional_volatility(
                        conditional_volatility=cond_vol.values if hasattr(cond_vol, 'values') else cond_vol,
                        dates=dates,
                        model_name=f'聚类{cluster_label} - 最佳模型',
                        output_path=str(plot_path),
                    )
        except Exception as e:
            print(f"  警告: 无法生成条件波动率图: {e}")
        
        # 5. 残差诊断图（使用最佳模型）
        try:
            best_model = results.get('best_model', {})
            if 'model' in best_model and best_model['model'] is not None:
                model = best_model['model']
                if hasattr(model, 'model_result') and model.model_result is not None:
                    std_resid = model.model_result.std_resid
                    dates = None
                    if panel_data is not None and 'Date' in panel_data.columns:
                        dates = panel_data['Date']
                    
                    plot_path = plots_dir / f"cluster_{cluster_label}_residuals_diagnostics.png"
                    visualizer.plot_residuals_diagnostics(
                        standardized_residuals=std_resid.values if hasattr(std_resid, 'values') else std_resid,
                        dates=dates,
                        model_name=f'聚类{cluster_label} - 最佳模型',
                        output_path=str(plot_path),
                    )
        except Exception as e:
            print(f"  警告: 无法生成残差诊断图: {e}")
    
    def _generate_html_report(
        self,
        output_path: Path,
        cluster_label: int,
        results: Dict[str, Any],
        cluster_results_json: Dict[str, Any],
        panel_data: Optional[pd.DataFrame] = None,
    ):
        """
        生成HTML可视化报告
        
        Parameters
        ----------
        output_path : Path
            输出目录路径
        cluster_label : int
            聚类标签
        results : Dict[str, Any]
            模型结果字典
        cluster_results_json : Dict[str, Any]
            JSON格式的结果字典
        panel_data : Optional[pd.DataFrame]
            面板数据
        """
        reports_dir = output_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        html_file = reports_dir / f"cluster_{cluster_label}_report.html"
        
        # 构建HTML内容
        html_content = self._build_html_report_content(
            cluster_label=cluster_label,
            results=results,
            cluster_results_json=cluster_results_json,
            panel_data=panel_data,
            plots_dir=output_path / "plots",
            sequences_dir=output_path / "sequences" / f"cluster_{cluster_label}",
        )
        
        try:
            with open(html_file, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"已生成HTML报告: {html_file}")
        except Exception as e:
            print(f"  警告: 无法生成HTML报告: {e}")
    
    def _format_number(self, value: Any, precision: int = 4, default: str = 'N/A') -> str:
        """
        安全格式化数值，避免格式化错误
        
        Parameters
        ----------
        value : Any
            要格式化的值
        precision : int
            小数位数
        default : str
            默认值（当值不是数值时）
        
        Returns
        -------
        str
            格式化后的字符串
        """
        if isinstance(value, (int, float)):
            if not np.isnan(value) and np.isfinite(value):
                return f"{value:.{precision}f}"
        return default
    
    def _build_html_report_content(
        self,
        cluster_label: int,
        results: Dict[str, Any],
        cluster_results_json: Dict[str, Any],
        panel_data: Optional[pd.DataFrame],
        plots_dir: Path,
        sequences_dir: Path,
    ) -> str:
        """构建HTML报告内容"""
        import base64
        from datetime import datetime
        
        # 准备图表路径（相对路径）
        plot_paths = {
            'optimization': f"../plots/cluster_{cluster_label}_optimization_comparison.png",
            'parameters': f"../plots/cluster_{cluster_label}_parameters_comparison.png",
            'alternative': f"../plots/cluster_{cluster_label}_alternative_comparison.png",
            'volatility': f"../plots/cluster_{cluster_label}_conditional_volatility.png",
            'residuals': f"../plots/cluster_{cluster_label}_residuals_diagnostics.png",
        }
        
        # HTML模板开始
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>聚类{cluster_label} - GARCH模型分析报告</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{ font-family: 'SimHei', Arial, sans-serif; }}
        .section {{ margin-bottom: 2rem; }}
        .table-responsive {{ max-height: 500px; overflow-y: auto; }}
        .improvement-positive {{ color: #06A77D; font-weight: bold; }}
        .improvement-negative {{ color: #F18F01; font-weight: bold; }}
        .chart-container {{ margin: 1rem 0; text-align: center; }}
        .chart-container img {{ max-width: 100%; height: auto; }}
    </style>
</head>
<body>
    <div class="container-fluid mt-4">
        <h1 class="mb-4">聚类{cluster_label} - GARCH模型分析报告</h1>
        <p class="text-muted">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <!-- 概览部分 -->
        <div class="section">
            <h2>概览</h2>
            <div class="row">
                <div class="col-md-6">
                    <table class="table table-bordered">
                        <tr><td><strong>聚类标签</strong></td><td>{cluster_label}</td></tr>
                        <tr><td><strong>数据行数</strong></td><td>{len(panel_data) if panel_data is not None else 'N/A'}</td></tr>
"""
        
        # 添加事件数量
        if panel_data is not None and 'Event_ID' in panel_data.columns:
            event_count = panel_data['Event_ID'].nunique()
            html += f"                        <tr><td><strong>事件数量</strong></td><td>{event_count}</td></tr>\n"
        
        # 最佳模型信息
        best_model = results.get('best_model', {})
        best_aic = best_model.get('aic', 'N/A')
        best_bic = best_model.get('bic', 'N/A')
        best_aic_str = self._format_number(best_aic, precision=4)
        best_bic_str = self._format_number(best_bic, precision=4)
        html += f"""                        <tr><td><strong>最佳模型</strong></td><td>{best_model.get('model_name', 'N/A')}</td></tr>
                        <tr><td><strong>最佳AIC</strong></td><td>{best_aic_str}</td></tr>
                        <tr><td><strong>最佳BIC</strong></td><td>{best_bic_str}</td></tr>
                    </table>
                </div>
            </div>
        </div>
        
        <!-- 基准模型结果 -->
        <div class="section">
            <h2>基准模型结果</h2>
"""
        
        baseline = results.get('baseline_model', {})
        baseline_params = baseline.get('params', {})
        if baseline_params:
            html += self._format_params_table(baseline_params, '基准模型')
        else:
            html += "<p>无参数数据</p>"
        
        html += """        </div>
        
        <!-- 扩展模型结果 -->
        <div class="section">
            <h2>扩展模型结果</h2>
"""
        
        extended_models = results.get('extended_models', {})
        if extended_models:
            html += '<div class="table-responsive"><table class="table table-striped table-bordered">'
            html += "<thead><tr><th>模型名称</th><th>AIC</th><th>BIC</th><th>X因子</th></tr></thead><tbody>"
            for name, info in extended_models.items():
                aic = info.get('aic', 'N/A')
                bic = info.get('bic', 'N/A')
                x_vars = ', '.join(info.get('x_vars', []))
                aic_str = self._format_number(aic, precision=4)
                bic_str = self._format_number(bic, precision=4)
                html += f"<tr><td>{name}</td><td>{aic_str}</td><td>{bic_str}</td><td>{x_vars}</td></tr>"
            html += "</tbody></table></div>"
        else:
            html += "<p>无扩展模型结果</p>"
        
        html += """        </div>
"""
        
        # 优化策略结果
        if 'optimization' in results and results['optimization'] is not None:
            opt_results = results['optimization']
            if 'error' not in opt_results:
                html += """        <div class="section">
            <h2>优化策略结果</h2>
"""
                html += f"<p><strong>最优尝试:</strong> {opt_results.get('best_attempt', 'N/A')}</p>"
                best_improvement = opt_results.get('best_improvement', 'N/A')
                best_imp_str = self._format_number(best_improvement, precision=4)
                best_imp_class = 'improvement-positive' if isinstance(best_improvement, (int, float)) and best_improvement > 0 else 'improvement-negative'
                html += f"<p><strong>AIC改进:</strong> <span class='{best_imp_class}'>{best_imp_str}</span></p>"
                
                # 优化尝试表格
                html += '<div class="table-responsive"><table class="table table-striped table-bordered">'
                html += "<thead><tr><th>尝试名称</th><th>描述</th><th>AIC</th><th>BIC</th><th>AIC改进</th><th>BIC改进</th></tr></thead><tbody>"
                for attempt in opt_results.get('attempts', []):
                    aic = attempt.get('aic', 'N/A')
                    bic = attempt.get('bic', 'N/A')
                    imp_aic = attempt.get('improvement_aic', 'N/A')
                    imp_bic = attempt.get('improvement_bic', 'N/A')
                    aic_str = self._format_number(aic, precision=4)
                    bic_str = self._format_number(bic, precision=4)
                    imp_aic_str = self._format_number(imp_aic, precision=4)
                    imp_bic_str = self._format_number(imp_bic, precision=4)
                    imp_aic_class = 'improvement-positive' if isinstance(imp_aic, (int, float)) and imp_aic > 0 else ('improvement-negative' if isinstance(imp_aic, (int, float)) else '')
                    imp_bic_class = 'improvement-positive' if isinstance(imp_bic, (int, float)) and imp_bic > 0 else ('improvement-negative' if isinstance(imp_bic, (int, float)) else '')
                    html += f"<tr><td>{attempt.get('name', 'N/A')}</td><td>{attempt.get('description', 'N/A')}</td>"
                    html += f"<td>{aic_str}</td>"
                    html += f"<td>{bic_str}</td>"
                    html += f"<td class='{imp_aic_class}'>{imp_aic_str}</td>"
                    html += f"<td class='{imp_bic_class}'>{imp_bic_str}</td></tr>"
                html += "</tbody></table></div>"
                
                # 优化对比图
                if (plots_dir / f"cluster_{cluster_label}_optimization_comparison.png").exists():
                    html += f'<div class="chart-container"><h4>优化尝试对比图</h4><img src="{plot_paths["optimization"]}" alt="优化对比图"></div>'
                
                html += """        </div>
"""
        
        # 替代方法结果（仅聚类1和2）
        if cluster_label in [1, 2] and 'alternative_approach' in results:
            alt_results = results['alternative_approach']
            if 'error' not in alt_results:
                html += """        <div class="section">
            <h2>替代投资组合方法结果</h2>
"""
                comparison = alt_results.get('comparison', {})
                alt_aic = alt_results.get('aic', 'N/A')
                alt_bic = alt_results.get('bic', 'N/A')
                alt_aic_str = self._format_number(alt_aic, precision=4)
                alt_bic_str = self._format_number(alt_bic, precision=4)
                html += f"<p><strong>AIC:</strong> {alt_aic_str}</p>"
                html += f"<p><strong>BIC:</strong> {alt_bic_str}</p>"
                if comparison:
                    aic_imp = comparison.get('aic_improvement')
                    bic_imp = comparison.get('bic_improvement')
                    recommendation = comparison.get('recommendation', 'N/A')
                    aic_imp_str = self._format_number(aic_imp, precision=4)
                    bic_imp_str = self._format_number(bic_imp, precision=4)
                    aic_imp_class = 'improvement-positive' if isinstance(aic_imp, (int, float)) and aic_imp < 0 else ('improvement-negative' if isinstance(aic_imp, (int, float)) else '')
                    bic_imp_class = 'improvement-positive' if isinstance(bic_imp, (int, float)) and bic_imp < 0 else ('improvement-negative' if isinstance(bic_imp, (int, float)) else '')
                    html += f"<p><strong>AIC改进:</strong> <span class='{aic_imp_class}'>{aic_imp_str}</span></p>"
                    html += f"<p><strong>BIC改进:</strong> <span class='{bic_imp_class}'>{bic_imp_str}</span></p>"
                    html += f"<p><strong>建议:</strong> {recommendation}</p>"
                
                # 替代方法对比图
                if (plots_dir / f"cluster_{cluster_label}_alternative_comparison.png").exists():
                    html += f'<div class="chart-container"><h4>替代方法对比图</h4><img src="{plot_paths["alternative"]}" alt="替代方法对比图"></div>'
                
                html += """        </div>
"""
        
        # 模型诊断图表
        html += """        <div class="section">
            <h2>模型诊断</h2>
"""
        if (plots_dir / f"cluster_{cluster_label}_conditional_volatility.png").exists():
            html += f'<div class="chart-container"><h4>条件波动率序列</h4><img src="{plot_paths["volatility"]}" alt="条件波动率图"></div>'
        if (plots_dir / f"cluster_{cluster_label}_residuals_diagnostics.png").exists():
            html += f'<div class="chart-container"><h4>残差诊断分析</h4><img src="{plot_paths["residuals"]}" alt="残差诊断图"></div>'
        
        html += """        </div>
        
        <!-- 数据下载链接 -->
        <div class="section">
            <h2>数据下载</h2>
            <ul>
                <li><a href="../model_results_cluster_{cluster_label}.json">详细JSON数据</a></li>
                <li><a href="../panel_data_cluster_{cluster_label}.csv">面板数据CSV</a></li>
            </ul>
"""
        
        # 序列数据链接
        if sequences_dir.exists():
            html += "            <h4>时间序列数据</h4><ul>"
            for seq_file in sequences_dir.glob("*.csv"):
                html += f'                <li><a href="../sequences/cluster_{cluster_label}/{seq_file.name}">{seq_file.name}</a></li>'
            html += "            </ul>"
        
        html += """        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>"""
        
        return html
    
    def _format_params_table(self, params_dict: Dict[str, Any], title: str) -> str:
        """格式化参数表格"""
        if not params_dict:
            return "<p>无参数数据</p>"
        
        # 提取参数
        if isinstance(params_dict, dict) and 'params' in params_dict:
            params = params_dict.get('params', {})
            std_err = params_dict.get('std_err', {})
            t_stat = params_dict.get('t_stat', {})
            p_value = params_dict.get('p_value', {})
        else:
            params = params_dict
            std_err = {}
            t_stat = {}
            p_value = {}
        
        html = f'<h4>{title}</h4><div class="table-responsive"><table class="table table-striped table-bordered">'
        html += "<thead><tr><th>参数</th><th>估计值</th><th>标准误</th><th>t统计量</th><th>p值</th></tr></thead><tbody>"
        
        for param_name in params.keys():
            val = params.get(param_name)
            se = std_err.get(param_name, 'N/A') if isinstance(std_err, dict) else 'N/A'
            t = t_stat.get(param_name, 'N/A') if isinstance(t_stat, dict) else 'N/A'
            p = p_value.get(param_name, 'N/A') if isinstance(p_value, dict) else 'N/A'
            
            val_str = self._format_number(val, precision=6)
            se_str = self._format_number(se, precision=6)
            t_str = self._format_number(t, precision=4)
            p_str = self._format_number(p, precision=6)
            
            html += f"<tr><td>{param_name}</td><td>{val_str}</td><td>{se_str}</td><td>{t_str}</td><td>{p_str}</td></tr>"
        
        html += "</tbody></table></div>"
        return html
    
    def save_results(
        self,
        output_dir: str,
        panel_data_by_cluster: Dict[int, pd.DataFrame],
        model_results_by_cluster: Dict[int, Dict[str, Any]],
    ):
        """
        保存分析结果
        
        Parameters
        ----------
        output_dir : str
            输出目录路径
        panel_data_by_cluster : Dict[int, pd.DataFrame]
            按聚类类别组织的面板数据
        model_results_by_cluster : Dict[int, Dict[str, Any]]
            按聚类类别组织的模型结果
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 保存面板数据
        for cluster_label, panel_data in panel_data_by_cluster.items():
            panel_file = output_path / f"panel_data_cluster_{cluster_label}.csv"
            panel_data.to_csv(panel_file, index=False, encoding='utf-8-sig')
            print(f"已保存面板数据: {panel_file}")
        
        # 2. 保存模型结果
        results_summary = []
        
        for cluster_label, results in model_results_by_cluster.items():
            if 'error' in results:
                continue
            
            # 保存该聚类类别的详细结果
            cluster_results_file = output_path / f"model_results_cluster_{cluster_label}.json"
            
            # 提取可序列化的结果
            cluster_results_json = {
                'cluster_label': cluster_label,
                'baseline_model': {
                    'aic': results['baseline_model']['aic'],
                    'bic': results['baseline_model']['bic'],
                    'params': results['baseline_model']['params'],
                },
                'extended_models': {
                    name: {
                        'aic': info['aic'],
                        'bic': info['bic'],
                        'params': info['params'],
                        'x_vars': info.get('x_vars', []),
                    }
                    for name, info in results['extended_models'].items()
                },
                'best_model': {
                    'model_name': results['best_model']['model_name'],
                    'aic': results['best_model']['aic'],
                    'bic': results['best_model']['bic'],
                    'params': results['best_model'].get('params'),
                },
            }
            
            # 添加优化结果（如果存在）
            if 'optimization' in results and results['optimization'] is not None:
                opt_results = results['optimization']
                if 'error' not in opt_results:
                    # 序列化优化尝试结果
                    optimization_attempts = []
                    for attempt in opt_results.get('attempts', []):
                        attempt_dict = {
                            'name': attempt.get('name'),
                            'description': attempt.get('description'),
                            'aic': attempt.get('aic'),
                            'bic': attempt.get('bic'),
                            'improvement_aic': attempt.get('improvement_aic'),
                            'improvement_bic': attempt.get('improvement_bic'),
                            'x_vars': attempt.get('x_vars', []),
                        }
                        
                        # 提取并保存GARCH参数
                        if 'model' in attempt and attempt['model'] is not None:
                            try:
                                attempt_dict['params'] = attempt['model'].get_model_params()
                                
                                # 提取条件波动率和标准化残差
                                if hasattr(attempt['model'], 'model_result') and attempt['model'].model_result is not None:
                                    try:
                                        cond_vol = attempt['model'].model_result.conditional_volatility
                                        std_resid = attempt['model'].model_result.std_resid
                                        attempt_dict['conditional_volatility'] = cond_vol.tolist() if hasattr(cond_vol, 'tolist') else list(cond_vol)
                                        attempt_dict['standardized_residuals'] = std_resid.tolist() if hasattr(std_resid, 'tolist') else list(std_resid)
                                    except Exception as e:
                                        print(f"    警告: 无法提取优化尝试 {attempt.get('name')} 的条件波动率或残差: {e}")
                                
                                # 提取诊断统计
                                try:
                                    diagnostics = attempt['model'].diagnostic_tests()
                                    attempt_dict['diagnostics'] = {
                                        'jarque_bera_test': {
                                            'statistic': float(diagnostics['jarque_bera_test']['statistic']),
                                            'pvalue': float(diagnostics['jarque_bera_test']['pvalue']),
                                        },
                                        'arch_lm_test': diagnostics['arch_lm_test'].to_dict() if hasattr(diagnostics['arch_lm_test'], 'to_dict') else str(diagnostics['arch_lm_test']),
                                    }
                                except Exception as e:
                                    print(f"    警告: 无法提取优化尝试 {attempt.get('name')} 的诊断统计: {e}")
                                
                            except Exception as e:
                                print(f"    警告: 无法提取优化尝试 {attempt.get('name')} 的参数: {e}")
                        
                        optimization_attempts.append(attempt_dict)
                    
                    cluster_results_json['optimization'] = {
                        'best_attempt': opt_results.get('best_attempt'),
                        'best_improvement': opt_results.get('best_improvement'),
                        'attempts': optimization_attempts,
                    }
                    
                    # 特别保存best_attempt的完整参数信息
                    if 'best_attempt' in opt_results and opt_results['best_attempt']:
                        best_attempt_name = opt_results['best_attempt']
                        best_attempt_obj = next(
                            (a for a in opt_results.get('attempts', []) if a.get('name') == best_attempt_name),
                            None
                        )
                        if best_attempt_obj and 'model' in best_attempt_obj and best_attempt_obj['model'] is not None:
                            try:
                                cluster_results_json['optimization']['best_attempt_params'] = best_attempt_obj['model'].get_model_params()
                            except Exception as e:
                                print(f"    警告: 无法提取best_attempt的参数: {e}")
                    
                    # 保存PCA信息（如果存在）
                    if 'pca_info' in opt_results and opt_results['pca_info'] is not None:
                        pca_info = opt_results['pca_info'].copy()
                        # 载荷矩阵已经是字典格式，可以直接保存
                        cluster_results_json['optimization']['pca_info'] = pca_info
                        
                        # 单独保存PCA载荷矩阵为CSV
                        if 'loadings_matrix' in pca_info:
                            pca_loadings_file = output_path / f"pca_loadings_cluster_{cluster_label}.csv"
                            loadings_dict = pca_info['loadings_matrix']
                            loadings_df = pd.DataFrame(loadings_dict)
                            loadings_df.to_csv(pca_loadings_file, index=True, encoding='utf-8-sig')
                            print(f"已保存PCA载荷矩阵: {pca_loadings_file}")
                else:
                    cluster_results_json['optimization'] = {'error': opt_results['error']}
            
            # 添加替代方法结果（如果存在）
            if 'alternative_approach' in results and results['alternative_approach'] is not None:
                alt_results = results['alternative_approach']
                if 'error' not in alt_results:
                    cluster_results_json['alternative_approach'] = {
                        'aic': alt_results.get('aic'),
                        'bic': alt_results.get('bic'),
                        'params': alt_results.get('params', {}),
                        'comparison': alt_results.get('comparison', {}),
                    }
                else:
                    cluster_results_json['alternative_approach'] = {'error': alt_results['error']}
            
            with open(cluster_results_file, 'w', encoding='utf-8') as f:
                json.dump(cluster_results_json, f, indent=2, ensure_ascii=False, default=str)
            
            # 保存条件波动率和残差序列到CSV
            self._save_model_sequences(
                output_path=output_path,
                cluster_label=cluster_label,
                results=results,
                panel_data=panel_data_by_cluster.get(cluster_label),
            )
            
            # 生成可视化图表
            self._generate_visualizations(
                output_path=output_path,
                cluster_label=cluster_label,
                results=results,
                panel_data=panel_data_by_cluster.get(cluster_label),
            )
            
            # 生成HTML报告
            self._generate_html_report(
                output_path=output_path,
                cluster_label=cluster_label,
                results=results,
                cluster_results_json=cluster_results_json,
                panel_data=panel_data_by_cluster.get(cluster_label),
            )
            
            # 添加到汇总
            summary_row = {
                'cluster_label': cluster_label,
                'best_model': results['best_model']['model_name'],
                'best_aic': results['best_model']['aic'],
                'best_bic': results['best_model']['bic'],
                'baseline_aic': results['baseline_model']['aic'],
                'baseline_bic': results['baseline_model']['bic'],
            }
            
            # 添加优化结果摘要
            if 'optimization' in results and results['optimization'] is not None:
                opt_results = results['optimization']
                if 'error' not in opt_results:
                    summary_row['optimization_best_attempt'] = opt_results.get('best_attempt')
                    summary_row['optimization_improvement'] = opt_results.get('best_improvement')
                else:
                    summary_row['optimization_best_attempt'] = 'error'
                    summary_row['optimization_improvement'] = None
            else:
                summary_row['optimization_best_attempt'] = None
                summary_row['optimization_improvement'] = None
            
            # 添加替代方法结果摘要
            if 'alternative_approach' in results and results['alternative_approach'] is not None:
                alt_results = results['alternative_approach']
                if 'error' not in alt_results:
                    summary_row['alternative_aic'] = alt_results.get('aic')
                    summary_row['alternative_bic'] = alt_results.get('bic')
                    comparison = alt_results.get('comparison', {})
                    summary_row['aic_improvement'] = comparison.get('aic_improvement')
                    summary_row['bic_improvement'] = comparison.get('bic_improvement')
                    summary_row['alternative_recommendation'] = comparison.get('recommendation')
                else:
                    summary_row['alternative_aic'] = None
                    summary_row['alternative_bic'] = None
                    summary_row['aic_improvement'] = None
                    summary_row['bic_improvement'] = None
                    summary_row['alternative_recommendation'] = 'error'
            else:
                summary_row['alternative_aic'] = None
                summary_row['alternative_bic'] = None
                summary_row['aic_improvement'] = None
                summary_row['bic_improvement'] = None
                summary_row['alternative_recommendation'] = None
            
            results_summary.append(summary_row)
        
        # 3. 保存汇总结果
        summary_df = pd.DataFrame(results_summary)
        summary_file = output_path / "model_summary.csv"
        summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
        print(f"已保存模型汇总: {summary_file}")
        
        # 4. 保存文本格式的摘要
        summary_text_file = output_path / "model_summary.txt"
        with open(summary_text_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("波动率模型估计结果摘要\n")
            f.write("=" * 80 + "\n\n")
            
            for cluster_label, results in model_results_by_cluster.items():
                if 'error' in results:
                    f.write(f"聚类类别 {cluster_label}: 错误 - {results['error']}\n\n")
                    continue
                
                f.write(f"聚类类别 {cluster_label}:\n")
                f.write(f"  最优模型: {results['best_model']['model_name']}\n")
                f.write(f"    最优AIC: {results['best_model']['aic']:.4f}\n")
                f.write(f"    最优BIC: {results['best_model']['bic']:.4f}\n")
                f.write(f"  基准模型:\n")
                f.write(f"    AIC: {results['baseline_model']['aic']:.4f}\n")
                f.write(f"    BIC: {results['baseline_model']['bic']:.4f}\n")
                f.write(f"  扩展模型数量: {len(results['extended_models'])}\n")
                
                # 添加优化结果摘要
                if 'optimization' in results and results['optimization'] is not None:
                    opt_results = results['optimization']
                    if 'error' not in opt_results:
                        f.write(f"  优化策略:\n")
                        f.write(f"    最优尝试: {opt_results.get('best_attempt', 'N/A')}\n")
                        best_improvement = opt_results.get('best_improvement', None)
                        improvement_str = f"{best_improvement:.4f}" if isinstance(best_improvement, (int, float)) else "N/A"
                        f.write(f"    AIC改进: {improvement_str}\n")
                        f.write(f"    尝试数量: {len(opt_results.get('attempts', []))}\n")
                        
                        # 列出所有尝试
                        for attempt in opt_results.get('attempts', []):
                            aic_val = attempt.get('aic', None)
                            improvement_val = attempt.get('improvement_aic', None)
                            aic_str = f"{aic_val:.4f}" if isinstance(aic_val, (int, float)) else "N/A"
                            improvement_str = f"{improvement_val:.4f}" if isinstance(improvement_val, (int, float)) else "N/A"
                            f.write(f"      - {attempt.get('description', attempt.get('name', 'Unknown'))}: ")
                            f.write(f"AIC={aic_str}, 改进={improvement_str}\n")
                        
                        # PCA信息
                        if 'pca_info' in opt_results and opt_results['pca_info'] is not None:
                            pca_info = opt_results['pca_info']
                            f.write(f"    PCA分析:\n")
                            f.write(f"      主成分数量: {pca_info.get('n_components', 'N/A')}\n")
                            f.write(f"      解释方差比: {[f'{v:.3f}' for v in pca_info.get('explained_variance_ratio', [])]}\n")
                            f.write(f"      累积方差: {[f'{v:.3f}' for v in pca_info.get('cumulative_variance', [])]}\n")
                    else:
                        f.write(f"  优化策略: 错误 - {opt_results['error']}\n")
                else:
                    f.write(f"  优化策略: 未启用\n")
                
                # 添加替代方法结果摘要
                if 'alternative_approach' in results and results['alternative_approach'] is not None:
                    alt_results = results['alternative_approach']
                    if 'error' not in alt_results:
                        f.write(f"  替代投资组合方法（绝对收益率）:\n")
                        f.write(f"    AIC: {alt_results.get('aic', 'N/A'):.4f}\n" if isinstance(alt_results.get('aic'), (int, float)) else f"    AIC: N/A\n")
                        f.write(f"    BIC: {alt_results.get('bic', 'N/A'):.4f}\n" if isinstance(alt_results.get('bic'), (int, float)) else f"    BIC: N/A\n")
                        
                        comparison = alt_results.get('comparison', {})
                        if comparison:
                            aic_imp = comparison.get('aic_improvement')
                            bic_imp = comparison.get('bic_improvement')
                            recommendation = comparison.get('recommendation', 'N/A')
                            
                            if aic_imp is not None:
                                f.write(f"    AIC改进: {aic_imp:.4f}\n")
                            if bic_imp is not None:
                                f.write(f"    BIC改进: {bic_imp:.4f}\n")
                            f.write(f"    建议: {recommendation}\n")
                    else:
                        f.write(f"  替代投资组合方法: 错误 - {alt_results['error']}\n")
                else:
                    f.write(f"  替代投资组合方法: 未启用\n")
                
                f.write("\n")
        
        print(f"已保存模型摘要: {summary_text_file}")


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="波动率分析：GJR-GARCH模型估计")
    
    parser.add_argument(
        "--events-json",
        type=str,
        default="events.json",
        help="事件JSON文件路径",
    )
    
    parser.add_argument(
        "--clustering-results",
        type=str,
        default="output/second_round/clustering_results.csv",
        help="聚类结果CSV文件路径",
    )
    
    parser.add_argument(
        "--events-dir",
        type=str,
        default="output/events",
        help="第一问结果目录路径",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/volatility_models",
        help="输出目录路径",
    )
    
    parser.add_argument(
        "--market-structure-code",
        type=str,
        default="5",
        help="日市场规模统计口径编码（默认：5，表示深股票；如果数据中没有该编码，将自动使用第一个可用编码）",
    )
    
    parser.add_argument(
        "--interbank-maturity",
        type=str,
        default="1d",
        help="银行间拆借期限类别（默认：1d）",
    )
    
    parser.add_argument(
        "--criterion",
        type=str,
        default="aic",
        choices=["aic", "bic"],
        help="模型选择准则（默认：aic）",
    )
    
    parser.add_argument(
        "--disable-optimization",
        action="store_true",
        default=False,
        help="禁用第十节优化策略（默认：启用）",
    )
    
    parser.add_argument(
        "--features-csv",
        type=str,
        default="output/second_round/features.csv",
        help="特征矩阵CSV文件路径（用于加载全局特征，默认：output/second_round/features.csv）",
    )
    
    def str_to_bool(v):
        if v is None:
            return True
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ('true', '1', 'yes', 'on')
        return bool(v)
    
    parser.add_argument(
        "--enable-alternative-approach",
        type=str_to_bool,
        default=True,
        nargs='?',
        const=True,
        help="启用第十一章节的替代投资组合方法（仅针对事件簇1和2，默认：启用）",
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("波动率分析：GJR-GARCH模型估计")
    print("=" * 80)
    
    # 创建分析器
    analyzer = VolatilityAnalyzer()
    
    # 构建面板数据（检查缓存）
    print("\n步骤1: 构建面板数据...")
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 检查是否已有面板数据文件
    panel_files_exist = True
    expected_clusters = set()
    if args.clustering_results:
        try:
            clustering_df = pd.read_csv(args.clustering_results, encoding='utf-8-sig')
            expected_clusters = set(clustering_df['cluster_label'].unique())
        except:
            pass
    
    # 检查所有预期的面板数据文件是否存在
    if expected_clusters:
        for cluster_label in expected_clusters:
            panel_file = output_path / f"panel_data_cluster_{cluster_label}.csv"
            if not panel_file.exists():
                panel_files_exist = False
                break
    else:
        panel_files_exist = False
    
    if panel_files_exist:
        print("  检测到已有面板数据文件，从缓存加载...")
        panel_data_by_cluster = {}
        for cluster_label in expected_clusters:
            panel_file = output_path / f"panel_data_cluster_{cluster_label}.csv"
            try:
                df = pd.read_csv(panel_file, encoding='utf-8-sig')
                # 确保Date列是datetime类型
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'])
                panel_data_by_cluster[int(cluster_label)] = df
                print(f"  已加载聚类类别 {cluster_label}: {len(df)} 行")
            except Exception as e:
                print(f"  警告: 加载聚类类别 {cluster_label} 的面板数据失败: {e}")
                panel_files_exist = False
                break
        
        if panel_files_exist:
            print(f"成功从缓存加载 {len(panel_data_by_cluster)} 个聚类类别的面板数据")
        else:
            print("  缓存加载失败，重新构建面板数据...")
            panel_data_by_cluster = analyzer.panel_builder.build_panel_data(
                events_json_path=args.events_json,
                clustering_results_path=args.clustering_results,
                events_dir=args.events_dir,
                market_structure_code=args.market_structure_code,
                interbank_maturity=args.interbank_maturity,
            )
            print(f"成功构建 {len(panel_data_by_cluster)} 个聚类类别的面板数据")
    else:
        panel_data_by_cluster = analyzer.panel_builder.build_panel_data(
            events_json_path=args.events_json,
            clustering_results_path=args.clustering_results,
            events_dir=args.events_dir,
            market_structure_code=args.market_structure_code,
            interbank_maturity=args.interbank_maturity,
        )
        print(f"成功构建 {len(panel_data_by_cluster)} 个聚类类别的面板数据")
    
    # 估计模型
    print("\n步骤2: 估计模型...")
    model_results_by_cluster = analyzer.fit_models_by_cluster(
        panel_data_by_cluster=panel_data_by_cluster,
        criterion=args.criterion,
        enable_optimization=not args.disable_optimization,
        features_csv_path=args.features_csv,
        events_dir=args.events_dir,
        enable_alternative_approach=args.enable_alternative_approach,
        events_json_path=args.events_json if args.enable_alternative_approach else None,
        clustering_results_path=args.clustering_results if args.enable_alternative_approach else None,
        market_structure_code=args.market_structure_code,
        interbank_maturity=args.interbank_maturity,
    )
    
    # 保存结果
    print("\n步骤3: 保存结果...")
    analyzer.save_results(
        output_dir=args.output_dir,
        panel_data_by_cluster=panel_data_by_cluster,
        model_results_by_cluster=model_results_by_cluster,
    )
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()


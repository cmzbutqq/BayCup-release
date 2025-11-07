"""波动率模型优化模块"""

from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np

from .panel_data_builder import PanelDataBuilder
from .gjr_garch_model import GJRGARCHModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class VolatilityOptimizer:
    """波动率模型优化器"""
    
    def __init__(
        self,
        panel_builder: PanelDataBuilder,
    ):
        """
        初始化波动率优化器
        
        Parameters
        ----------
        panel_builder : PanelDataBuilder
            面板数据构建器实例
        """
        self.panel_builder = panel_builder
    
    def optimize_cluster_0(
        self,
        panel_data: pd.DataFrame,
        returns: pd.Series,
        jump_dummy: pd.Series,
        baseline_aic: Optional[float] = None,
        baseline_bic: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        对事件簇0进行优化（共识型行业事件）
        
        尝试一：添加Event_Intensity滞后1期变量
        尝试二：使用Event_Intensity_MA3代替Event_Intensity
        尝试三：使用Kernel_1代替Event_Intensity
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : pd.Series
            JumpDummy变量序列
        baseline_aic : Optional[float]
            基准模型AIC值
        baseline_bic : Optional[float]
            基准模型BIC值
        
        Returns
        -------
        Dict[str, Any]
            优化结果字典，包含：
            - attempts: 所有尝试的结果列表
            - best_attempt: 最优尝试名称
            - best_improvement: 最优改进幅度
        """
        results = {
            'attempts': [],
            'best_attempt': None,
            'best_improvement': None,
        }
        
        # 尝试一：添加Event_Intensity滞后1期变量
        try:
            print("    尝试一：添加Event_Intensity滞后1期变量...")
            lag_series = self.panel_builder.add_lag_variables(
                panel_data,
                var_name='Event_Intensity',
                lag=1,
            )
            
            # 创建X因子DataFrame
            x_vars_lag = pd.DataFrame({
                'Event_Intensity_Lag1': lag_series,
            }, index=panel_data.index)
            
            # 拟合模型
            model = GJRGARCHModel()
            result = model.fit_with_variance_exog(
                returns,
                jump_dummy=jump_dummy,
                x_vars=x_vars_lag,
            )
            
            aic = result.aic if hasattr(result, 'aic') else None
            bic = result.bic if hasattr(result, 'bic') else None
            
            improvement_aic = None
            improvement_bic = None
            if baseline_aic is not None and aic is not None:
                improvement_aic = baseline_aic - aic
            if baseline_bic is not None and bic is not None:
                improvement_bic = baseline_bic - bic
            
            results['attempts'].append({
                'name': 'lag_intensity',
                'description': '添加Event_Intensity滞后1期变量',
                'model': model,
                'result': result,
                'aic': aic,
                'bic': bic,
                'improvement_aic': improvement_aic,
                'improvement_bic': improvement_bic,
                'x_vars': ['Event_Intensity_Lag1'],
            })
            
            if aic is not None:
                improvement_str = f"{improvement_aic:.2f}" if improvement_aic is not None else "N/A"
                print(f"      尝试一完成: AIC={aic:.2f}, 改进={improvement_str}")
        except Exception as e:
            print(f"      尝试一失败: {e}")
        
        # 尝试二：使用Event_Intensity_MA3代替Event_Intensity
        try:
            print("    尝试二：使用Event_Intensity_MA3代替Event_Intensity...")
            ma_series = self.panel_builder.add_moving_average(
                panel_data,
                var_name='Event_Intensity',
                window=3,
            )
            
            # 创建X因子DataFrame
            x_vars_ma = pd.DataFrame({
                'Event_Intensity_MA3': ma_series,
            }, index=panel_data.index)
            
            # 拟合模型
            model = GJRGARCHModel()
            result = model.fit_with_variance_exog(
                returns,
                jump_dummy=jump_dummy,
                x_vars=x_vars_ma,
            )
            
            aic = result.aic if hasattr(result, 'aic') else None
            bic = result.bic if hasattr(result, 'bic') else None
            
            improvement_aic = None
            improvement_bic = None
            if baseline_aic is not None and aic is not None:
                improvement_aic = baseline_aic - aic
            if baseline_bic is not None and bic is not None:
                improvement_bic = baseline_bic - bic
            
            results['attempts'].append({
                'name': 'ma3_intensity',
                'description': '使用Event_Intensity_MA3代替Event_Intensity',
                'model': model,
                'result': result,
                'aic': aic,
                'bic': bic,
                'improvement_aic': improvement_aic,
                'improvement_bic': improvement_bic,
                'x_vars': ['Event_Intensity_MA3'],
            })
            
            if aic is not None:
                improvement_str = f"{improvement_aic:.2f}" if improvement_aic is not None else "N/A"
                print(f"      尝试二完成: AIC={aic:.2f}, 改进={improvement_str}")
        except Exception as e:
            print(f"      尝试二失败: {e}")
        
        # 尝试三：使用Kernel_1代替Event_Intensity
        try:
            print("    尝试三：使用Kernel_1代替Event_Intensity...")
            if 'Kernel_1' in panel_data.columns:
                # 创建X因子DataFrame
                x_vars_kernel1 = pd.DataFrame({
                    'Kernel_1': panel_data['Kernel_1'],
                }, index=panel_data.index)
                
                # 拟合模型
                model = GJRGARCHModel()
                result = model.fit_with_variance_exog(
                    returns,
                    jump_dummy=jump_dummy,
                    x_vars=x_vars_kernel1,
                )
                
                aic = result.aic if hasattr(result, 'aic') else None
                bic = result.bic if hasattr(result, 'bic') else None
                
                improvement_aic = None
                improvement_bic = None
                if baseline_aic is not None and aic is not None:
                    improvement_aic = baseline_aic - aic
                if baseline_bic is not None and bic is not None:
                    improvement_bic = baseline_bic - bic
                
                results['attempts'].append({
                    'name': 'kernel1_intensity',
                    'description': '使用Kernel_1代替Event_Intensity',
                    'model': model,
                    'result': result,
                    'aic': aic,
                    'bic': bic,
                    'improvement_aic': improvement_aic,
                    'improvement_bic': improvement_bic,
                    'x_vars': ['Kernel_1'],
                })
                
                if aic is not None:
                    improvement_str = f"{improvement_aic:.2f}" if improvement_aic is not None else "N/A"
                    print(f"      尝试三完成: AIC={aic:.2f}, 改进={improvement_str}")
            else:
                print("      尝试三跳过: 面板数据中缺少Kernel_1列")
        except Exception as e:
            print(f"      尝试三失败: {e}")
        
        # 选择最优尝试（基于AIC改进）
        valid_attempts = [
            a for a in results['attempts']
            if a.get('aic') is not None and a.get('improvement_aic') is not None and a['improvement_aic'] > 0
        ]
        
        if valid_attempts:
            best_attempt = max(valid_attempts, key=lambda x: x['improvement_aic'])
            results['best_attempt'] = best_attempt['name']
            results['best_improvement'] = best_attempt['improvement_aic']
            print(f"    最优尝试: {best_attempt['name']} (AIC改进={best_attempt['improvement_aic']:.2f})")
        else:
            print("    警告: 所有尝试都未能改进基准模型")
        
        return results
    
    def _compute_market_shock(
        self,
        panel_data: pd.DataFrame,
        returns: pd.Series,
        event_id_col: str = 'Event_ID',
    ) -> pd.Series:
        """
        计算本事件昨日的市场冲击 ε_{t-1}^2
        
        市场冲击 = returns^2（收益率的平方）
        对于每个事件：
        - 事件第一天：市场冲击为0（因为没有"昨日"）
        - 事件第二天及以后：市场冲击为昨日收益率的平方
        - 不跨事件边界
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID 列
        returns : pd.Series
            投资组合收益率序列，索引需与panel_data对齐
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.Series
            市场冲击序列 ε_{t-1}^2，每个事件的第一天为0
        """
        # 计算收益率的平方
        returns_squared = returns ** 2
        
        # 创建市场冲击序列
        market_shock = pd.Series(index=panel_data.index, dtype=float)
        
        # 按Event_ID分组，为每个事件单独计算市场冲击
        for event_id, group in panel_data.groupby(event_id_col):
            group_indices = group.index
            
            # 获取该事件的收益率平方值
            event_returns_sq = returns_squared.loc[group_indices].values
            
            # 生成滞后一期的市场冲击：第一天为0，后续为昨日收益率的平方
            shock_values = np.zeros(len(event_returns_sq))
            if len(event_returns_sq) > 1:
                # 从第二天开始，使用前一天的收益率平方
                shock_values[1:] = event_returns_sq[:-1]
            
            market_shock.loc[group_indices] = shock_values
        
        return market_shock
    
    def optimize_cluster_1_2(
        self,
        panel_data: pd.DataFrame,
        returns: pd.Series,
        jump_dummy: pd.Series,
        cluster_label: int,
        global_features: Optional[Dict[int, Dict[str, float]]] = None,
        baseline_aic: Optional[float] = None,
        baseline_bic: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        对事件簇1和2进行优化（舆情与主题炒作事件、宏观或结构性变革事件）
        
        尝试一：构造交互项
        尝试二：核函数PCA
        
        注意：所有因子（交互项和PCA主成分）都需要：
        1. 相对于收益率序列滞后一期
        2. 乘以本事件昨日的市场冲击 ε_{t-1}^2（事件第一天乘以0，不跨事件边界）
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : pd.Series
            JumpDummy变量序列
        cluster_label : int
            事件簇标签（1或2）
        global_features : Optional[Dict[int, Dict[str, float]]]
            全局特征字典，用于获取B_E_1（簇2需要）
        baseline_aic : Optional[float]
            基准模型AIC值
        baseline_bic : Optional[float]
            基准模型BIC值
        
        Returns
        -------
        Dict[str, Any]
            优化结果字典，包含：
            - attempts: 所有尝试的结果列表
            - best_attempt: 最优尝试名称
            - best_improvement: 最优改进幅度
            - pca_info: PCA分析信息（如果进行了PCA）
        """
        results = {
            'attempts': [],
            'best_attempt': None,
            'best_improvement': None,
            'pca_info': None,
        }
        
        # 计算市场冲击序列 ε_{t-1}^2（所有因子都需要乘以这个）
        market_shock = self._compute_market_shock(panel_data, returns)
        
        # 尝试一：构造交互项
        try:
            print(f"    尝试一：构造交互项（簇{cluster_label}）...")
            
            # 添加时间衰减变量（簇2需要）
            if cluster_label == 2:
                time_decay_series = self.panel_builder.add_time_decay(panel_data)
                panel_data_with_decay = panel_data.copy()
                panel_data_with_decay['time_decay'] = time_decay_series
            else:
                panel_data_with_decay = panel_data
            
            # 添加交互项
            panel_data_with_interactions = self.panel_builder.add_interaction_terms(
                panel_data_with_decay,
                cluster_label=cluster_label,
                global_features=global_features,
            )
            
            # 根据簇类别选择交互项
            if cluster_label == 1:
                # 簇1：尝试Interaction_1单独、Interaction_2单独、两者同时
                interaction_configs = [
                    (['Interaction_1'], 'Interaction_1单独'),
                    (['Interaction_2'], 'Interaction_2单独'),
                    (['Interaction_1', 'Interaction_2'], 'Interaction_1和Interaction_2同时'),
                ]
            else:  # cluster_label == 2
                # 簇2：尝试Interaction_3单独、Interaction_4单独、两者同时
                interaction_configs = [
                    (['Interaction_3'], 'Interaction_3单独'),
                    (['Interaction_4'], 'Interaction_4单独'),
                    (['Interaction_3', 'Interaction_4'], 'Interaction_3和Interaction_4同时'),
                ]
            
            for interaction_cols, description in interaction_configs:
                # 检查列是否存在
                available_cols = [col for col in interaction_cols if col in panel_data_with_interactions.columns]
                if not available_cols:
                    continue
                
                try:
                    # 为每个交互项添加滞后一期处理（相对于收益率序列滞后一期）
                    lag_interaction_data = {}
                    lag_col_names = []
                    for col in available_cols:
                        lag_series = self.panel_builder.add_lag_variables(
                            panel_data_with_interactions,
                            var_name=col,
                            lag=1,
                        )
                        lag_col_name = f'{col}_Lag1'
                        lag_interaction_data[lag_col_name] = lag_series
                        lag_col_names.append(lag_col_name)
                    
                    # 创建X因子DataFrame（使用滞后变量）
                    x_vars_interaction = pd.DataFrame(
                        lag_interaction_data,
                        index=panel_data.index,
                    )
                    
                    # 将所有因子乘以本事件昨日的市场冲击 ε_{t-1}^2
                    for col in x_vars_interaction.columns:
                        x_vars_interaction[col] = x_vars_interaction[col] * market_shock
                    
                    # 拟合模型
                    model = GJRGARCHModel()
                    result = model.fit_with_variance_exog(
                        returns,
                        jump_dummy=jump_dummy,
                        x_vars=x_vars_interaction,
                    )
                    
                    aic = result.aic if hasattr(result, 'aic') else None
                    bic = result.bic if hasattr(result, 'bic') else None
                    
                    improvement_aic = None
                    improvement_bic = None
                    if baseline_aic is not None and aic is not None:
                        improvement_aic = baseline_aic - aic
                    if baseline_bic is not None and bic is not None:
                        improvement_bic = baseline_bic - bic
                    
                    results['attempts'].append({
                        'name': f'interaction_{"_".join(available_cols)}',
                        'description': description + '（滞后一期，乘以市场冲击）',
                        'model': model,
                        'result': result,
                        'aic': aic,
                        'bic': bic,
                        'improvement_aic': improvement_aic,
                        'improvement_bic': improvement_bic,
                        'x_vars': lag_col_names,
                    })
                    
                    if aic is not None:
                        improvement_str = f"{improvement_aic:.2f}" if improvement_aic is not None else "N/A"
                        print(f"      {description}: AIC={aic:.2f}, 改进={improvement_str}")
                except Exception as e:
                    print(f"      {description}失败: {e}")
        
        except Exception as e:
            print(f"      尝试一失败: {e}")
        
        # 尝试二：核函数PCA
        try:
            print("    尝试二：核函数PCA分析...")
            
            # 应用PCA
            panel_data_with_pca, pca, scaler = self.panel_builder.apply_kernel_pca(
                panel_data,
                n_components=3,
            )
            
            # 提取主成分列
            pc_cols = [col for col in panel_data_with_pca.columns if col.startswith('PC')]
            if not pc_cols:
                print("      警告: PCA未生成主成分列")
            else:
                # 为每个PCA主成分添加滞后一期处理（相对于收益率序列滞后一期）
                lag_pca_data = {}
                lag_pc_col_names = []
                for col in pc_cols:
                    lag_series = self.panel_builder.add_lag_variables(
                        panel_data_with_pca,
                        var_name=col,
                        lag=1,
                    )
                    lag_col_name = f'{col}_Lag1'
                    lag_pca_data[lag_col_name] = lag_series
                    lag_pc_col_names.append(lag_col_name)
                
                # 创建X因子DataFrame（使用滞后变量）
                x_vars_pca = pd.DataFrame(
                    lag_pca_data,
                    index=panel_data.index,
                )
                
                # 将所有因子乘以本事件昨日的市场冲击 ε_{t-1}^2
                for col in x_vars_pca.columns:
                    x_vars_pca[col] = x_vars_pca[col] * market_shock
                
                # 拟合模型
                model = GJRGARCHModel()
                result = model.fit_with_variance_exog(
                    returns,
                    jump_dummy=jump_dummy,
                    x_vars=x_vars_pca,
                )
                
                aic = result.aic if hasattr(result, 'aic') else None
                bic = result.bic if hasattr(result, 'bic') else None
                
                improvement_aic = None
                improvement_bic = None
                if baseline_aic is not None and aic is not None:
                    improvement_aic = baseline_aic - aic
                if baseline_bic is not None and bic is not None:
                    improvement_bic = baseline_bic - bic
                
                # 保存PCA信息
                pca_info = {
                    'n_components': len(pc_cols),
                    'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
                    'cumulative_variance': np.cumsum(pca.explained_variance_ratio_).tolist(),
                    'components': pca.components_.tolist(),
                    'feature_names': [f'Kernel_{i}' for i in [0, 1, 2, 4, 5]],
                }
                
                # 构建载荷矩阵（主成分 × 原始特征）
                loadings = pd.DataFrame(
                    pca.components_.T,
                    columns=[f'PC{i+1}' for i in range(len(pc_cols))],
                    index=[f'Kernel_{i}' for i in [0, 1, 2, 4, 5]],
                )
                pca_info['loadings_matrix'] = loadings.to_dict()
                
                results['pca_info'] = pca_info
                
                results['attempts'].append({
                    'name': 'kernel_pca',
                    'description': f'核函数PCA（{len(pc_cols)}个主成分，滞后一期，乘以市场冲击）',
                    'model': model,
                    'result': result,
                    'aic': aic,
                    'bic': bic,
                    'improvement_aic': improvement_aic,
                    'improvement_bic': improvement_bic,
                    'x_vars': lag_pc_col_names,
                    'pca_info': pca_info,
                })
                
                if aic is not None:
                    improvement_str = f"{improvement_aic:.2f}" if improvement_aic is not None else "N/A"
                    print(f"      尝试二完成: AIC={aic:.2f}, 改进={improvement_str}")
                    print(f"      PCA解释方差比: {[f'{v:.3f}' for v in pca.explained_variance_ratio_]}")
        
        except Exception as e:
            print(f"      尝试二失败: {e}")
        
        # 选择最优尝试（基于AIC改进）
        valid_attempts = [
            a for a in results['attempts']
            if a.get('aic') is not None and a.get('improvement_aic') is not None and a['improvement_aic'] > 0
        ]
        
        if valid_attempts:
            best_attempt = max(valid_attempts, key=lambda x: x['improvement_aic'])
            results['best_attempt'] = best_attempt['name']
            results['best_improvement'] = best_attempt['improvement_aic']
            print(f"    最优尝试: {best_attempt['name']} (AIC改进={best_attempt['improvement_aic']:.2f})")
        else:
            print("    警告: 所有尝试都未能改进基准模型")
        
        return results
    
    def apply_optimization(
        self,
        panel_data: pd.DataFrame,
        returns: pd.Series,
        jump_dummy: pd.Series,
        cluster_label: int,
        global_features: Optional[Dict[int, Dict[str, float]]] = None,
        baseline_aic: Optional[float] = None,
        baseline_bic: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        应用优化策略（主入口方法）
        
        根据事件簇类别调用相应的优化方法
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : pd.Series
            JumpDummy变量序列
        cluster_label : int
            事件簇标签（0, 1, 或2）
        global_features : Optional[Dict[int, Dict[str, float]]]
            全局特征字典
        baseline_aic : Optional[float]
            基准模型AIC值
        baseline_bic : Optional[float]
            基准模型BIC值
        
        Returns
        -------
        Dict[str, Any]
            优化结果字典
        """
        if cluster_label == 0:
            return self.optimize_cluster_0(
                panel_data,
                returns,
                jump_dummy,
                baseline_aic=baseline_aic,
                baseline_bic=baseline_bic,
            )
        elif cluster_label in [1, 2]:
            return self.optimize_cluster_1_2(
                panel_data,
                returns,
                jump_dummy,
                cluster_label=cluster_label,
                global_features=global_features,
                baseline_aic=baseline_aic,
                baseline_bic=baseline_bic,
            )
        else:
            print(f"警告: 未知的事件簇标签 {cluster_label}，跳过优化")
            return {
                'attempts': [],
                'best_attempt': None,
                'best_improvement': None,
            }


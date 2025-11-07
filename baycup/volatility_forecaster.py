"""波动率递归预测模块"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple


class VolatilityForecaster:
    """波动率递归预测器"""
    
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
    
    def __init__(self, garch_params: Dict[int, Dict[str, float]]):
        """
        初始化波动率预测器
        
        Parameters
        ----------
        garch_params : Dict[int, Dict[str, float]]
            GARCH参数字典，键为聚类标签（0, 1, 2），值为参数字典
        """
        self.garch_params = garch_params
    
    def initialize_variance(
        self,
        portfolio_returns: pd.Series,
        cluster_label: int,
    ) -> Tuple[float, float]:
        """
        初始化方差（t₀+2日）
        
        根据前3天的组合收益率序列计算初始方差和残差
        
        Parameters
        ----------
        portfolio_returns : pd.Series
            组合收益率序列，至少包含前3天（t₀, t₀+1, t₀+2）
        cluster_label : int
            聚类标签（0, 1, 2）
        
        Returns
        -------
        Tuple[float, float]
            (初始方差σ²_{t₀+2}, t₀+2日的残差ε_{t₀+2})
        """
        if cluster_label not in self.garch_params:
            raise ValueError(f"未找到聚类 {cluster_label} 的GARCH参数")
        
        params = self.garch_params[cluster_label]
        c = params['c']
        phi_1 = params['phi_1']
        
        # 确保有至少3天的数据
        if len(portfolio_returns) < 3:
            raise ValueError(f"需要至少3天的收益率数据，实际只有{len(portfolio_returns)}天")
        
        # 提取前3天的收益率，确保转换为float（使用安全转换）
        R_t0 = self.safe_float(portfolio_returns.iloc[0])
        R_t1 = self.safe_float(portfolio_returns.iloc[1])
        R_t2 = self.safe_float(portfolio_returns.iloc[2])
        
        # 验证所有值都是float类型
        if not isinstance(R_t0, (int, float)) or not isinstance(R_t1, (int, float)) or not isinstance(R_t2, (int, float)):
            raise ValueError(f"收益率转换后不是float类型: R_t0={type(R_t0)}, R_t1={type(R_t1)}, R_t2={type(R_t2)}")
        if not isinstance(c, (int, float)) or not isinstance(phi_1, (int, float)):
            raise ValueError(f"GARCH参数不是float类型: c={type(c)}, phi_1={type(phi_1)}")
        
        # 计算t₀+2日的预测均值
        mu_t2 = c + phi_1 * R_t1
        
        # 验证mu_t2是float
        if not isinstance(mu_t2, (int, float)):
            raise ValueError(f"mu_t2计算后不是float类型: {type(mu_t2)} = {mu_t2}, c={c}, phi_1={phi_1}, R_t1={R_t1}")
        
        # 计算t₀+2日的残差
        epsilon_t2 = R_t2 - mu_t2
        
        # 验证epsilon_t2是float
        if not isinstance(epsilon_t2, (int, float)):
            raise ValueError(f"epsilon_t2计算后不是float类型: {type(epsilon_t2)} = {epsilon_t2}, R_t2={R_t2} (type: {type(R_t2)}), mu_t2={mu_t2} (type: {type(mu_t2)})")
        
        # 计算初始方差：前3天的样本方差
        variance_t2 = np.var([R_t0, R_t1, R_t2])
        
        return variance_t2, epsilon_t2
    
    def forecast_variance(
        self,
        current_variance: float,
        current_residual: float,
        cluster_label: int,
        external_var: Optional[float] = None,
    ) -> float:
        """
        递归预测下一日方差
        
        Parameters
        ----------
        current_variance : float
            当前方差 σ²_t
        current_residual : float
            当前残差 ε_t
        cluster_label : int
            聚类标签（0, 1, 2）
        external_var : Optional[float]
            外部变量值（簇0：Event_Intensity，簇2：Interaction_4）
        
        Returns
        -------
        float
            预测的下一日方差 σ²_{t+1}
        """
        if cluster_label not in self.garch_params:
            raise ValueError(f"未找到聚类 {cluster_label} 的GARCH参数")
        
        params = self.garch_params[cluster_label]
        omega = params['omega']
        alpha = params['alpha']
        gamma = params['gamma']
        beta = params['beta']
        
        # 计算指示函数：当ε_t < 0时，I_t = 1；否则为0
        I_t = 1.0 if current_residual < 0 else 0.0
        
        # 计算残差平方
        epsilon_sq = current_residual ** 2
        
        # 基础GJR-GARCH项
        variance_next = omega + (alpha + gamma * I_t) * epsilon_sq + beta * current_variance
        
        # 根据聚类添加外部变量项
        if cluster_label == 0:
            # 簇0：添加Event_Intensity项
            if external_var is None:
                raise ValueError("簇0需要Event_Intensity外部变量")
            delta_intensity = params.get('delta_intensity', 0.0)
            variance_next += delta_intensity * external_var
        elif cluster_label == 2:
            # 簇2：添加Interaction_4项
            if external_var is None:
                raise ValueError("簇2需要Interaction_4外部变量")
            delta_interaction = params.get('delta_interaction', 0.0)
            variance_next += delta_interaction * external_var
        
        # 簇1不需要外部变量
        
        return variance_next
    
    def compute_interaction_4(
        self,
        initial_breadth: float,
        current_date_index: int,
        event_start_index: int = 0,
    ) -> float:
        """
        计算Interaction_4值（簇2）
        
        Parameters
        ----------
        initial_breadth : float
            初始广度 B_E(1)
        current_date_index : int
            当前日期索引（相对于事件开始日期）
        event_start_index : int, default=0
            事件开始日期索引（通常为0）
        
        Returns
        -------
        float
            Interaction_4值
        """
        # Interaction_4_t = B_E(1) * (1 / (t - t₀ + 1))
        t_minus_t0 = current_date_index - event_start_index
        if t_minus_t0 < 0:
            return 0.0
        
        interaction_4 = initial_breadth * (1.0 / (t_minus_t0 + 1))
        return interaction_4
    
    def forecast_volatility_series(
        self,
        portfolio_returns: pd.Series,
        cluster_label: int,
        event_start_date: str,
        event_result_df: Optional[pd.DataFrame] = None,
        intensity_predictor=None,
        initial_breadth: Optional[float] = None,
    ) -> pd.Series:
        """
        预测整个事件窗口的波动率序列
        
        Parameters
        ----------
        portfolio_returns : pd.Series
            组合收益率序列（索引为日期）
        cluster_label : int
            聚类标签（0, 1, 2）
        event_start_date : str
            事件开始日期
        event_result_df : Optional[pd.DataFrame]
            事件分析结果DataFrame（用于获取初始广度等）
        intensity_predictor
            Event_Intensity预测器（簇0需要）
        initial_breadth : Optional[float]
            初始广度B_E(1)（簇2需要）
        
        Returns
        -------
        pd.Series
            预测的波动率序列（方差）
        """
        # 初始化
        variance_t2, epsilon_t2 = self.initialize_variance(portfolio_returns, cluster_label)
        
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
        
        # 预测Event_Intensity（簇0）
        predicted_intensity = None
        if cluster_label == 0 and intensity_predictor is not None:
            # 这里需要早期特征，暂时使用None，实际应用中需要传入特征矩阵
            # predicted_intensity = intensity_predictor.predict(...)
            pass
        
        # 递归预测（从t₀+3开始）
        for i in range(3, len(dates)):
            # 当前日期索引
            current_date_idx = i
            prev_date_idx = i - 1
            
            # 获取前一日收益率和残差（使用安全转换）
            R_prev = self.safe_float(portfolio_returns.iloc[prev_date_idx])
            R_curr = self.safe_float(portfolio_returns.iloc[current_date_idx])
            
            # 计算当前残差
            mu_curr = c + phi_1 * R_prev
            epsilon_curr = R_curr - mu_curr
            
            # 获取前一日方差
            prev_variance = variance_series.iloc[prev_date_idx]
            
            # 计算外部变量
            external_var = None
            if cluster_label == 0:
                # 簇0：使用预测的Event_Intensity
                external_var = predicted_intensity
            elif cluster_label == 2:
                # 簇2：计算Interaction_4
                if initial_breadth is not None:
                    external_var = self.compute_interaction_4(
                        initial_breadth=initial_breadth,
                        current_date_index=current_date_idx,
                        event_start_index=0,
                    )
            
            # 预测下一日方差
            next_variance = self.forecast_variance(
                current_variance=prev_variance,
                current_residual=epsilon_curr,
                cluster_label=cluster_label,
                external_var=external_var,
            )
            
            # 保存预测值
            if current_date_idx < len(variance_series):
                variance_series.iloc[current_date_idx] = next_variance
        
        return variance_series


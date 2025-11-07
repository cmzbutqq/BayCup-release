"""投资策略优化模块"""

import numpy as np
from typing import Optional, Tuple
from scipy.optimize import minimize
from scipy.stats import norm


class StrategyOptimizer:
    """投资策略优化器（均值-方差-CVaR优化）"""
    
    def __init__(
        self,
        transaction_cost: float = 0.0005,
        risk_free_rate: float = 0.0,
        cvar_limit: float = 0.03,
        confidence_level: float = 0.95,
    ):
        """
        初始化策略优化器
        
        Parameters
        ----------
        transaction_cost : float, default=0.0005
            交易成本（0.05%）
        risk_free_rate : float, default=0.0
            无风险利率
        cvar_limit : float, default=0.03
            CVaR限制（3%）
        confidence_level : float, default=0.95
            置信水平（95%）
        """
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate
        self.cvar_limit = cvar_limit
        self.confidence_level = confidence_level
    
    def compute_cvar(
        self,
        expected_return: float,
        variance: float,
        confidence_level: float = 0.95,
    ) -> float:
        """
        计算条件风险价值（CVaR）
        
        假设收益率服从正态分布
        
        Parameters
        ----------
        expected_return : float
            预期收益率
        variance : float
            方差
        confidence_level : float, default=0.95
            置信水平
        
        Returns
        -------
        float
            CVaR值
        """
        std = np.sqrt(variance)
        alpha = 1 - confidence_level
        
        # VaR（风险价值）
        var = -norm.ppf(alpha) * std + expected_return
        
        # CVaR（条件风险价值）
        # CVaR = E[R | R <= VaR]
        if std > 0:
            z_alpha = norm.ppf(alpha)
            cvar = -std * norm.pdf(z_alpha) / alpha + expected_return
        else:
            cvar = expected_return
        
        return -cvar  # 返回负值（损失）
    
    def optimize_portfolio(
        self,
        expected_return: float,
        variance: float,
        current_weight: float = 1.0,
    ) -> Tuple[float, dict]:
        """
        优化投资组合权重
        
        由于只有一个资产（等权重组合），优化问题简化为：
        - 最大化经交易成本调整后的夏普比率
        - 约束：权重在[0.5, 1.0]之间，CVaR <= L_max
        
        Parameters
        ----------
        expected_return : float
            预期收益率
        variance : float
            方差
        current_weight : float, default=1.0
            当前权重
        
        Returns
        -------
        Tuple[float, dict]
            (最优权重, 优化结果信息)
        """
        # 定义目标函数：最小化负夏普比率（即最大化夏普比率）
        def objective(weight: float) -> float:
            """目标函数：最小化负夏普比率"""
            weight_change = abs(weight - current_weight)
            net_expected_return = expected_return - self.transaction_cost * weight_change - self.risk_free_rate
            std = np.sqrt(variance * (weight ** 2))
            if std > 0:
                sharpe_ratio = net_expected_return / std
            else:
                sharpe_ratio = 0.0
            return -sharpe_ratio  # 返回负值，因为要最小化
        
        # 定义CVaR约束函数
        def cvar_constraint(weight: float) -> float:
            """CVaR约束：CVaR <= L_max，返回约束值（应该 <= 0）"""
            weight_change = abs(weight - current_weight)
            net_expected_return = expected_return - self.transaction_cost * weight_change - self.risk_free_rate
            cvar = self.compute_cvar(
                expected_return=net_expected_return,
                variance=variance * (weight ** 2),
                confidence_level=self.confidence_level,
            )
            return self.cvar_limit - cvar  # 返回 L_max - CVaR，应该 >= 0
        
        # 初始权重（从当前权重开始，但确保在[0.5, 1.0]范围内）
        initial_weight = np.clip(current_weight, 0.5, 1.0)
        
        # 优化权重
        try:
            result = minimize(
                fun=objective,
                x0=[initial_weight],
                method='SLSQP',
                bounds=[(0.5, 1.0)],
                constraints={'type': 'ineq', 'fun': cvar_constraint},
                options={'maxiter': 100, 'ftol': 1e-6},
            )
            
            if result.success:
                optimal_weight = float(np.clip(result.x[0], 0.5, 1.0))
            else:
                # 优化失败，使用启发式方法
                # 先检查满仓时的CVaR
                weight_change_full = abs(1.0 - current_weight)
                net_expected_return_full = expected_return - self.transaction_cost * weight_change_full - self.risk_free_rate
                cvar_full = self.compute_cvar(
                    expected_return=net_expected_return_full,
                    variance=variance,
                    confidence_level=self.confidence_level,
                )
                
                if cvar_full <= self.cvar_limit:
                    # 满仓满足约束，使用满仓
                    optimal_weight = 1.0
                else:
                    # 满仓不满足约束，降低权重
                    # 使用二分法找到满足约束的最大权重
                    low, high = 0.5, 1.0
                    for _ in range(20):  # 最多20次迭代
                        mid = (low + high) / 2
                        weight_change_mid = abs(mid - current_weight)
                        net_expected_return_mid = expected_return - self.transaction_cost * weight_change_mid - self.risk_free_rate
                        cvar_mid = self.compute_cvar(
                            expected_return=net_expected_return_mid,
                            variance=variance * (mid ** 2),
                            confidence_level=self.confidence_level,
                        )
                        if cvar_mid <= self.cvar_limit:
                            low = mid
                        else:
                            high = mid
                        if high - low < 1e-6:
                            break
                    optimal_weight = low
        except Exception as e:
            # 优化失败，使用启发式方法
            weight_change_full = abs(1.0 - current_weight)
            net_expected_return_full = expected_return - self.transaction_cost * weight_change_full - self.risk_free_rate
            cvar_full = self.compute_cvar(
                expected_return=net_expected_return_full,
            variance=variance,
            confidence_level=self.confidence_level,
        )
        
            if cvar_full <= self.cvar_limit:
                optimal_weight = 1.0
        else:
                optimal_weight = 0.5  # 保守策略，使用最小权重
        
        # 确保权重在[0.5, 1.0]范围内
        optimal_weight = float(np.clip(optimal_weight, 0.5, 1.0))
        
        # 重新计算调整后的指标
        weight_change_adj = abs(optimal_weight - current_weight)
        net_expected_return_adj = expected_return - self.transaction_cost * weight_change_adj - self.risk_free_rate
        
        cvar_adj = self.compute_cvar(
            expected_return=net_expected_return_adj,
            variance=variance * (optimal_weight ** 2),
            confidence_level=self.confidence_level,
        )
        
        std_adj = np.sqrt(variance * (optimal_weight ** 2))
        if std_adj > 0:
            sharpe_ratio_adj = net_expected_return_adj / std_adj
        else:
            sharpe_ratio_adj = 0.0
        
        result_info = {
            'optimal_weight': optimal_weight,
            'expected_return': net_expected_return_adj,
            'variance': variance * (optimal_weight ** 2),
            'std': std_adj,
            'sharpe_ratio': sharpe_ratio_adj,
            'cvar': cvar_adj,
            'transaction_cost_paid': self.transaction_cost * weight_change_adj,
        }
        
        return optimal_weight, result_info
    
    def compute_directional_signal(
        self,
        early_returns: np.ndarray,
        signal_strength: float = 0.005,
    ) -> float:
        """
        计算方向性信号（基于前3天平均异常收益）
        
        这是原策略的方法，使用简单的符号判断方法。
        
        Parameters
        ----------
        early_returns : np.ndarray
            前3天的异常收益率序列
        signal_strength : float, default=0.005
            信号强度（0.5%）
        
        Returns
        -------
        float
            预期收益率（+signal_strength 或 -signal_strength）
        """
        if len(early_returns) == 0:
            return 0.0
        
        mean_return = np.mean(early_returns)
        
        if mean_return > 0:
            return signal_strength
        elif mean_return < 0:
            return -signal_strength
        else:
            return 0.0
    
    def compute_predicted_return_signal(
        self,
        early_features: dict,
        return_predictor,
        predicted_cluster: int,
    ) -> float:
        """
        计算预测收益率信号（基于收益预测模型）
        
        这是新策略的方法，使用XGBoost回归模型预测收益率，并根据聚类类别调整。
        
        Parameters
        ----------
        early_features : dict
            18个早期特征（F1-F18）
        return_predictor : ReturnPredictor
            收益预测模型实例
        predicted_cluster : int
            预测的聚类标签（0, 1, 2）
        
        Returns
        -------
        float
            调整后的预期收益率
        """
        import pandas as pd
        
        # 将 early_features 转换为 DataFrame
        feature_df = pd.DataFrame([early_features])
        
        # 使用收益预测模型预测基础收益率
        predicted_return = return_predictor.predict(feature_df)[0]
        
        # 根据聚类类别调整收益率
        adjusted_return = return_predictor.adjust_by_cluster(
            predicted_return=predicted_return,
            cluster_label=predicted_cluster,
        )
        
        return float(adjusted_return)


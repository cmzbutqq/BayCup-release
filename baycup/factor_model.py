"""三因子模型估计模块"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from statsmodels.api import OLS, add_constant


class FactorModelEstimator:
    """Fama-French三因子模型估计器"""
    
    def __init__(self):
        self.models: Dict[str, Dict] = {}
    
    def estimate_model(
        self,
        data: pd.DataFrame,
        stock_code: str,
        estimation_window_data: pd.DataFrame,
    ) -> Dict:
        """
        估计单只股票的三因子模型
        
        Parameters
        ----------
        data : pd.DataFrame
            完整数据框（用于验证）
        stock_code : str
            股票代码
        estimation_window_data : pd.DataFrame
            估计窗口内的数据，必须包含:
            - excess_returns: 超额收益率
            - RiskPremium: 市场风险溢价
            - SMB: 市值因子
            - HML: 账面市值比因子
        
        Returns
        -------
        Dict
            包含估计参数的字典:
            - alpha: 截距项
            - beta_m: 市场因子暴露
            - beta_smb: 市值因子暴露
            - beta_hml: 账面市值比因子暴露
            - r_squared: R²值
        """
        # estimation_window_data应该已经是筛选好的数据，直接使用
        # 如果还包含code列，需要筛选
        if 'code' in estimation_window_data.columns:
            stock_data = estimation_window_data[
                estimation_window_data['code'] == stock_code
            ].copy()
        else:
            stock_data = estimation_window_data.copy()
        
        if stock_data.empty:
            raise ValueError(f"股票 {stock_code} 在估计窗口内无数据")
        
        # 移除缺失值（如果还没有处理过）
        required_cols = ['excess_returns', 'RiskPremium', 'SMB', 'HML']
        stock_data = stock_data[required_cols].dropna()
        
        # 至少需要30个观测值，但建议至少60个
        if len(stock_data) < 30:
            raise ValueError(f"股票 {stock_code} 在估计窗口内的有效数据点不足30个")
        elif len(stock_data) < 60:
            import warnings
            warnings.warn(f"股票 {stock_code} 的估计窗口数据点较少 ({len(stock_data)}个)，建议至少60个以获得更可靠的估计结果")
        
        # 准备回归数据
        y = stock_data['excess_returns'].values
        X = stock_data[['RiskPremium', 'SMB', 'HML']].values
        X = add_constant(X)  # 添加常数项（alpha）
        
        # OLS回归
        model = OLS(y, X)
        results = model.fit()
        
        # 提取参数
        params = results.params
        alpha = params[0]
        beta_m = params[1]
        beta_smb = params[2]
        beta_hml = params[3]
        
        # 处理pvalues（可能是Series或ndarray）
        if hasattr(results.pvalues, 'to_dict'):
            pvalues_dict = results.pvalues.to_dict()
        else:
            # 如果是ndarray，转换为字典
            pvalues_dict = {
                f'param_{i}': float(results.pvalues[i])
                for i in range(len(results.pvalues))
            }
        
        # 计算残差标准差 σ(ε_i)
        residuals = results.resid
        residual_std = np.std(residuals, ddof=1)  # 使用样本标准差
        
        return {
            'alpha': alpha,
            'beta_m': beta_m,
            'beta_smb': beta_smb,
            'beta_hml': beta_hml,
            'r_squared': results.rsquared,
            'pvalues': pvalues_dict,
            'residual_std': residual_std,  # 残差标准差 σ(ε_i)
        }
    
    def calculate_abnormal_returns(
        self,
        data: pd.DataFrame,
        stock_code: str,
        model_params: Dict,
    ) -> pd.Series:
        """
        计算异常收益率
        
        Parameters
        ----------
        data : pd.DataFrame
            包含股票收益率和因子数据的数据框
        stock_code : str
            股票代码
        model_params : Dict
            模型参数（alpha, beta_m, beta_smb, beta_hml）
        
        Returns
        -------
        pd.Series
            异常收益率序列
        """
        # 筛选该股票的数据
        stock_data = data[data['code'] == stock_code].copy()
        
        if stock_data.empty:
            raise ValueError(f"股票 {stock_code} 在数据中不存在")
        
        # 计算预测收益
        expected_returns = (
            model_params['alpha']
            + model_params['beta_m'] * stock_data['RiskPremium']
            + model_params['beta_smb'] * stock_data['SMB']
            + model_params['beta_hml'] * stock_data['HML']
        )
        
        # 计算异常收益
        abnormal_returns = stock_data['excess_returns'] - expected_returns
        
        return abnormal_returns


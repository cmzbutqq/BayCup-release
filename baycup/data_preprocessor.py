"""数据预处理模块"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


class DataPreprocessor:
    """数据预处理器"""
    
    @staticmethod
    def align_dates(
        stock_data: pd.DataFrame,
        factor_data: pd.DataFrame,
        risk_free_rate_data: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        对齐所有数据源的日期
        
        Parameters
        ----------
        stock_data : pd.DataFrame
            股票数据
        factor_data : pd.DataFrame
            三因子数据
        risk_free_rate_data : pd.DataFrame
            无风险利率数据
        
        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            对齐后的股票数据、三因子数据、无风险利率数据
        """
        # 获取所有数据的日期集合
        stock_dates = set(stock_data['time'].dt.date)
        factor_dates = set(factor_data['TradingDate'].dt.date)
        rf_dates = set(risk_free_rate_data['TradingDate'].dt.date)
        
        # 找到所有数据源的交集日期
        common_dates = stock_dates & factor_dates & rf_dates
        
        if not common_dates:
            raise ValueError("未找到所有数据源的共同交易日")
        
        # 筛选共同日期
        stock_data_aligned = stock_data[
            stock_data['time'].dt.date.isin(common_dates)
        ].copy()
        
        factor_data_aligned = factor_data[
            factor_data['TradingDate'].dt.date.isin(common_dates)
        ].copy()
        
        rf_data_aligned = risk_free_rate_data[
            risk_free_rate_data['TradingDate'].dt.date.isin(common_dates)
        ].copy()
        
        return stock_data_aligned, factor_data_aligned, rf_data_aligned
    
    @staticmethod
    def fill_missing_values(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
        """
        填充缺失值
        
        Parameters
        ----------
        df : pd.DataFrame
            数据框
        method : str
            填充方法: "ffill"（前向填充）或 "bfill"（后向填充）
        
        Returns
        -------
        pd.DataFrame
            填充后的数据框
        """
        df_filled = df.copy()
        
        if method == "ffill":
            df_filled = df_filled.ffill()
        elif method == "bfill":
            df_filled = df_filled.bfill()
        elif method == "interpolate":
            df_filled = df_filled.interpolate(method='linear', limit_direction='both')
        
        # 如果仍有缺失值，使用0填充（对于因子数据和利率数据）
        df_filled = df_filled.fillna(0)
        
        return df_filled
    
    @staticmethod
    def calculate_returns(price_data: pd.DataFrame, price_col: str = 'close') -> pd.DataFrame:
        """
        计算收益率
        
        Parameters
        ----------
        price_data : pd.DataFrame
            价格数据，必须包含 'code' 和时间列
        price_col : str
            价格列名，默认为 'close'
        
        Returns
        -------
        pd.DataFrame
            包含收益率的DataFrame
        """
        df = price_data.copy()
        
        # 确保按股票代码和时间排序
        time_col = 'time' if 'time' in df.columns else 'TradingDate'
        df = df.sort_values(['code', time_col])
        
        # 按股票分组计算收益率
        df['returns'] = df.groupby('code')[price_col].pct_change()
        
        return df
    
    @staticmethod
    def remove_outliers(
        df: pd.DataFrame,
        column: str,
        lower_bound: float = -0.2,
        upper_bound: float = 0.2,
    ) -> pd.DataFrame:
        """
        移除异常值
        
        Parameters
        ----------
        df : pd.DataFrame
            数据框
        column : str
            要检查的列名
        lower_bound : float
            下界
        upper_bound : float
            上界
        
        Returns
        -------
        pd.DataFrame
            移除异常值后的数据框
        """
        df_clean = df.copy()
        
        # 标记异常值
        mask = (df_clean[column] >= lower_bound) & (df_clean[column] <= upper_bound)
        df_clean = df_clean[mask]
        
        return df_clean
    
    @staticmethod
    def create_merged_dataframe(
        stock_returns: pd.DataFrame,
        factor_data: pd.DataFrame,
        risk_free_rate_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        创建合并的数据框，用于回归分析
        
        Parameters
        ----------
        stock_returns : pd.DataFrame
            股票收益率数据
        factor_data : pd.DataFrame
            三因子数据
        risk_free_rate_data : pd.DataFrame
            无风险利率数据
        
        Returns
        -------
        pd.DataFrame
            合并后的数据框
        """
        # 标准化日期列
        stock_returns = stock_returns.copy()
        stock_returns['date'] = stock_returns['time'].dt.date if 'time' in stock_returns.columns else stock_returns['TradingDate'].dt.date
        factor_data = factor_data.copy()
        factor_data['date'] = factor_data['TradingDate'].dt.date
        risk_free_rate_data = risk_free_rate_data.copy()
        risk_free_rate_data['date'] = risk_free_rate_data['TradingDate'].dt.date
        
        # 合并因子数据和无风险利率
        market_data = pd.merge(
            factor_data[['date', 'RiskPremium', 'SMB', 'HML']],
            risk_free_rate_data[['date', 'RiskFreeRate']],
            on='date',
            how='inner'
        )
        
        # 合并股票数据
        result = pd.merge(
            stock_returns,
            market_data,
            on='date',
            how='inner'
        )
        
        # 计算超额收益率
        result['excess_returns'] = result['returns'] - result['RiskFreeRate']
        
        return result


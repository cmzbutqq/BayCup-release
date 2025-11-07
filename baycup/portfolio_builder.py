"""投资组合构建模块"""

import pandas as pd
import numpy as np
from typing import List, Optional


class PortfolioBuilder:
    """投资组合构建器"""
    
    @staticmethod
    def build_equal_weight_portfolio(
        stock_returns: pd.DataFrame,
        date_col: str = 'date',
        code_col: str = 'code',
        return_col: str = 'returns',
    ) -> pd.DataFrame:
        """
        构建等权重投资组合收益率
        
        对每个交易日，将当日所有股票的收益率进行等权重平均：
        R_{p,t} = (1/N) * Σ R_{i,t}
        
        其中 N 是当日有数据的股票数量
        
        Parameters
        ----------
        stock_returns : pd.DataFrame
            股票收益率数据，必须包含：
            - date_col: 交易日期
            - code_col: 股票代码
            - return_col: 收益率
        date_col : str, default='date'
            日期列名
        code_col : str, default='code'
            股票代码列名
        return_col : str, default='returns'
            收益率列名
        
        Returns
        -------
        pd.DataFrame
            投资组合收益率时间序列，包含：
            - date: 交易日期
            - portfolio_return: 组合收益率
            - n_stocks: 当日参与计算的股票数量
        """
        # 验证必需的列是否存在
        required_cols = [date_col, code_col, return_col]
        missing_cols = [col for col in required_cols if col not in stock_returns.columns]
        if missing_cols:
            raise ValueError(f"缺少必需的列: {missing_cols}")
        
        # 复制数据以避免修改原始数据
        df = stock_returns[[date_col, code_col, return_col]].copy()
        
        # 确保收益率是数值类型
        df[return_col] = pd.to_numeric(df[return_col], errors='coerce')
        
        # 移除缺失值（某日某股票无数据时，该股票不参与当日计算）
        df = df.dropna(subset=[return_col])
        
        if df.empty:
            raise ValueError("经过清理后，没有有效的收益率数据")
        
        # 按日期分组，计算每日等权重平均收益率
        portfolio_data = df.groupby(date_col).agg({
            return_col: ['mean', 'count'],
        }).reset_index()
        
        # 展平列名
        portfolio_data.columns = [date_col, 'portfolio_return', 'n_stocks']
        
        # 确保日期列是datetime类型
        portfolio_data[date_col] = pd.to_datetime(portfolio_data[date_col])
        
        # 按日期排序
        portfolio_data = portfolio_data.sort_values(date_col).reset_index(drop=True)
        
        # 重命名日期列为date（统一格式）
        if date_col != 'date':
            portfolio_data = portfolio_data.rename(columns={date_col: 'date'})
        
        return portfolio_data
    
    @staticmethod
    def build_absolute_return_portfolio(
        stock_returns: pd.DataFrame,
        date_col: str = 'date',
        code_col: str = 'code',
        return_col: str = 'returns',
    ) -> pd.DataFrame:
        """
        构建绝对收益率投资组合
        
        对每个交易日，将当日所有股票的收益率的绝对值进行等权重平均：
        R_{abs,t} = (1/N) * Σ |R_{i,t}|
        
        其中 N 是当日有数据的股票数量
        
        该方法假设：对盈利股票做多，对亏损股票做空，统一使用绝对收益率。
        这样构建的投资组合收益率本身就是波动率的一种度量，可以更好地捕捉
        事件对股票的影响，避免多空抵消的问题。
        
        Parameters
        ----------
        stock_returns : pd.DataFrame
            股票收益率数据，必须包含：
            - date_col: 交易日期
            - code_col: 股票代码
            - return_col: 收益率
        date_col : str, default='date'
            日期列名
        code_col : str, default='code'
            股票代码列名
        return_col : str, default='returns'
            收益率列名
        
        Returns
        -------
        pd.DataFrame
            投资组合绝对收益率时间序列，包含：
            - date: 交易日期
            - portfolio_return: 组合绝对收益率
            - n_stocks: 当日参与计算的股票数量
        """
        # 验证必需的列是否存在
        required_cols = [date_col, code_col, return_col]
        missing_cols = [col for col in required_cols if col not in stock_returns.columns]
        if missing_cols:
            raise ValueError(f"缺少必需的列: {missing_cols}")
        
        # 复制数据以避免修改原始数据
        df = stock_returns[[date_col, code_col, return_col]].copy()
        
        # 确保收益率是数值类型
        df[return_col] = pd.to_numeric(df[return_col], errors='coerce')
        
        # 移除缺失值（某日某股票无数据时，该股票不参与当日计算）
        df = df.dropna(subset=[return_col])
        
        if df.empty:
            raise ValueError("经过清理后，没有有效的收益率数据")
        
        # 对收益率取绝对值
        df[return_col] = df[return_col].abs()
        
        # 按日期分组，计算每日等权重平均绝对收益率
        portfolio_data = df.groupby(date_col).agg({
            return_col: ['mean', 'count'],
        }).reset_index()
        
        # 展平列名
        portfolio_data.columns = [date_col, 'portfolio_return', 'n_stocks']
        
        # 确保日期列是datetime类型
        portfolio_data[date_col] = pd.to_datetime(portfolio_data[date_col])
        
        # 按日期排序
        portfolio_data = portfolio_data.sort_values(date_col).reset_index(drop=True)
        
        # 重命名日期列为date（统一格式）
        if date_col != 'date':
            portfolio_data = portfolio_data.rename(columns={date_col: 'date'})
        
        return portfolio_data
    
    @staticmethod
    def build_portfolio_for_event(
        stock_returns: pd.DataFrame,
        event_start_date: str,
        event_end_date: str,
        date_col: str = 'date',
        code_col: str = 'code',
        return_col: str = 'returns',
    ) -> pd.DataFrame:
        """
        为特定事件构建投资组合收益率
        
        在事件窗口期内，构建等权重投资组合
        
        Parameters
        ----------
        stock_returns : pd.DataFrame
            股票收益率数据
        event_start_date : str
            事件开始日期 (YYYY-MM-DD)
        event_end_date : str
            事件结束日期 (YYYY-MM-DD)
        date_col : str, default='date'
            日期列名
        code_col : str, default='code'
            股票代码列名
        return_col : str, default='returns'
            收益率列名
        
        Returns
        -------
        pd.DataFrame
            事件窗口期内的投资组合收益率时间序列
        """
        # 筛选事件窗口期内的数据
        start_dt = pd.to_datetime(event_start_date)
        end_dt = pd.to_datetime(event_end_date)
        
        # 确保日期列是datetime类型
        df = stock_returns.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # 筛选日期范围
        mask = (df[date_col] >= start_dt) & (df[date_col] <= end_dt)
        event_data = df[mask].copy()
        
        if event_data.empty:
            raise ValueError(
                f"在事件窗口期 [{event_start_date}, {event_end_date}] 内没有数据"
            )
        
        # 构建等权重投资组合
        portfolio = PortfolioBuilder.build_equal_weight_portfolio(
            event_data,
            date_col=date_col,
            code_col=code_col,
            return_col=return_col,
        )
        
        return portfolio
    
    @staticmethod
    def build_absolute_return_portfolio_for_event(
        stock_returns: pd.DataFrame,
        event_start_date: str,
        event_end_date: str,
        date_col: str = 'date',
        code_col: str = 'code',
        return_col: str = 'returns',
    ) -> pd.DataFrame:
        """
        为特定事件构建绝对收益率投资组合
        
        在事件窗口期内，构建绝对收益率投资组合（对收益率取绝对值后等权重平均）
        
        Parameters
        ----------
        stock_returns : pd.DataFrame
            股票收益率数据
        event_start_date : str
            事件开始日期 (YYYY-MM-DD)
        event_end_date : str
            事件结束日期 (YYYY-MM-DD)
        date_col : str, default='date'
            日期列名
        code_col : str, default='code'
            股票代码列名
        return_col : str, default='returns'
            收益率列名
        
        Returns
        -------
        pd.DataFrame
            事件窗口期内的绝对收益率投资组合时间序列
        """
        # 筛选事件窗口期内的数据
        start_dt = pd.to_datetime(event_start_date)
        end_dt = pd.to_datetime(event_end_date)
        
        # 确保日期列是datetime类型
        df = stock_returns.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # 筛选日期范围
        mask = (df[date_col] >= start_dt) & (df[date_col] <= end_dt)
        event_data = df[mask].copy()
        
        if event_data.empty:
            raise ValueError(
                f"在事件窗口期 [{event_start_date}, {event_end_date}] 内没有数据"
            )
        
        # 构建绝对收益率投资组合
        portfolio = PortfolioBuilder.build_absolute_return_portfolio(
            event_data,
            date_col=date_col,
            code_col=code_col,
            return_col=return_col,
        )
        
        return portfolio


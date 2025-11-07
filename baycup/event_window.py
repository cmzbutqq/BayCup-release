"""事件窗口动态确定模块"""

import pandas as pd
import numpy as np
from typing import Optional, Dict
from statsmodels.tsa.stattools import adfuller


class EventWindow:
    """事件窗口动态确定器"""
    
    @staticmethod
    def adf_test(series: pd.Series, maxlag: Optional[int] = None) -> bool:
        """
        对序列进行ADF平稳性检验
        
        Parameters
        ----------
        series : pd.Series
            待检验的时间序列
        maxlag : int, optional
            最大滞后阶数，如果为None则自动选择
        
        Returns
        -------
        bool
            True表示通过平稳性检验（p值<0.01），False表示不通过
        """
        if len(series) < 10:  # 至少需要10个观测值
            return False
        
        try:
            result = adfuller(series.dropna(), maxlag=maxlag, autolag='AIC')
            pvalue = result[1]  # p值
            # p值小于0.01表示拒绝原假设（序列非平稳），即序列平稳（更严格的判定）
            return pvalue < 0.01
        except Exception as e:
            # 如果检验失败，默认返回False
            return False
    
    @classmethod
    def determine_event_window_end(
        cls,
        ar_series: pd.Series,
        event_start_date: pd.Timestamp,
        initial_window_length: int,
        stability_test_window: int,
        trading_dates: pd.DatetimeIndex,
    ) -> pd.Timestamp:
        """
        动态确定事件窗口终点
        
        Parameters
        ----------
        ar_series : pd.Series
            异常收益率序列，索引为日期
        event_start_date : pd.Timestamp
            事件开始日期
        initial_window_length : int
            初始预测终点相对起点的长度L（交易日）
        stability_test_window : int
            平稳性检验滑动窗口长度（交易日）
        trading_dates : pd.DatetimeIndex
            所有交易日的索引
        
        Returns
        -------
        pd.Timestamp
            事件窗口终点日期
        """
        # 找到事件开始日期在交易日索引中的位置
        if event_start_date not in trading_dates:
            # 如果事件开始日期不是交易日，找到最近的下一个交易日
            future_dates = trading_dates[trading_dates >= event_start_date]
            if len(future_dates) == 0:
                raise ValueError(f"事件开始日期 {event_start_date} 后无交易数据")
            event_start_idx = trading_dates.get_loc(future_dates[0])
        else:
            event_start_idx = trading_dates.get_loc(event_start_date)
        
        # 计算初始预测终点
        initial_end_idx = event_start_idx + initial_window_length
        
        if initial_end_idx >= len(trading_dates):
            # 如果初始终点超出数据范围，使用最后一个交易日
            return trading_dates[-1]
        
        initial_end_date = trading_dates[initial_end_idx]
        
        # 从初始终点开始，获取用于检验的AR序列区间
        test_start_idx = initial_end_idx
        test_end_idx = min(test_start_idx + stability_test_window, len(trading_dates) - 1)
        
        # 提取该区间的AR序列
        test_dates = trading_dates[test_start_idx:test_end_idx + 1]
        test_ar = ar_series.reindex(test_dates).dropna()
        
        if len(test_ar) < 10:
            # 如果数据不足，使用初始终点
            return initial_end_date
        
        # 对初始区间进行平稳性检验
        is_stationary = cls.adf_test(test_ar)
        
        if is_stationary:
            # 如果通过检验，终点往前移动
            current_end_idx = initial_end_idx
            final_end_idx = current_end_idx
            
            # 持续前移，直至不通过检验
            while current_end_idx > event_start_idx:
                current_end_idx -= 1
                test_start_idx = current_end_idx
                test_end_idx = min(test_start_idx + stability_test_window, len(trading_dates) - 1)
                
                if test_end_idx <= test_start_idx:
                    break
                
                test_dates = trading_dates[test_start_idx:test_end_idx + 1]
                test_ar = ar_series.reindex(test_dates).dropna()
                
                if len(test_ar) < 10:
                    break
                
                if cls.adf_test(test_ar):
                    final_end_idx = current_end_idx
                else:
                    # 不通过检验，停止前移
                    break
            
            # 如果最终终点等于或早于事件开始日期，认为窗口长度为0（事件对该股票没有影响）
            if final_end_idx <= event_start_idx:
                return trading_dates[event_start_idx]  # 返回事件开始日期，标记窗口长度为0
            
            return trading_dates[final_end_idx]
        else:
            # 如果第一次不通过，终点往后顺延
            current_end_idx = initial_end_idx
            final_end_idx = None
            
            # 持续后移，直至首次通过检验
            max_attempts = 100  # 防止无限循环
            attempts = 0
            
            while current_end_idx < len(trading_dates) - 1 and attempts < max_attempts:
                current_end_idx += 1
                test_start_idx = current_end_idx
                test_end_idx = min(test_start_idx + stability_test_window, len(trading_dates) - 1)
                
                if test_end_idx <= test_start_idx:
                    break
                
                test_dates = trading_dates[test_start_idx:test_end_idx + 1]
                test_ar = ar_series.reindex(test_dates).dropna()
                
                if len(test_ar) < 10:
                    current_end_idx += 1
                    attempts += 1
                    continue
                
                if cls.adf_test(test_ar):
                    final_end_idx = current_end_idx
                    break
                
                attempts += 1
            
            if final_end_idx is None:
                # 如果始终不通过，使用初始终点或数据最后日期
                final_end_date = min(initial_end_date, trading_dates[-1])
            else:
                final_end_date = trading_dates[final_end_idx]
            
            # 如果最终终点等于或早于事件开始日期，认为窗口长度为0（事件对该股票没有影响）
            final_end_idx_check = trading_dates.get_loc(final_end_date)
            if final_end_idx_check <= event_start_idx:
                return trading_dates[event_start_idx]  # 返回事件开始日期，标记窗口长度为0
            
            return final_end_date
    
    @classmethod
    def determine_all_stock_windows(
        cls,
        ar_dict: Dict[str, pd.Series],
        event_start_date: pd.Timestamp,
        initial_window_length: int,
        stability_test_window: int,
        trading_dates: pd.DatetimeIndex,
    ) -> Dict[str, pd.Timestamp]:
        """
        为所有股票确定事件窗口终点
        
        Parameters
        ----------
        ar_dict : Dict[str, pd.Series]
            每只股票的异常收益率序列字典
        event_start_date : pd.Timestamp
            事件开始日期
        initial_window_length : int
            初始预测终点相对起点的长度L（交易日）
        stability_test_window : int
            平稳性检验滑动窗口长度（交易日）
        trading_dates : pd.DatetimeIndex
            所有交易日的索引
        
        Returns
        -------
        Dict[str, pd.Timestamp]
            每只股票的事件窗口终点字典
        """
        window_ends = {}
        
        for stock_code, ar_series in ar_dict.items():
            try:
                end_date = cls.determine_event_window_end(
                    ar_series=ar_series,
                    event_start_date=event_start_date,
                    initial_window_length=initial_window_length,
                    stability_test_window=stability_test_window,
                    trading_dates=trading_dates,
                )
                window_ends[stock_code] = end_date
            except Exception as e:
                print(f"警告: 股票 {stock_code} 的事件窗口终点确定失败: {e}")
                # 使用初始终点作为后备
                if event_start_date in trading_dates:
                    event_start_idx = trading_dates.get_loc(event_start_date)
                else:
                    future_dates = trading_dates[trading_dates >= event_start_date]
                    if len(future_dates) == 0:
                        # 无法确定，使用事件开始日期（窗口长度为0）
                        window_ends[stock_code] = event_start_date
                        continue
                    event_start_idx = trading_dates.get_loc(future_dates[0])
                
                initial_end_idx = min(event_start_idx + initial_window_length, len(trading_dates) - 1)
                backup_end_date = trading_dates[initial_end_idx]
                
                # 检查后备终点是否早于或等于事件开始日期
                if initial_end_idx <= event_start_idx:
                    window_ends[stock_code] = event_start_date  # 窗口长度为0
                else:
                    window_ends[stock_code] = backup_end_date
        
        return window_ends


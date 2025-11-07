"""事件冲击核函数计算模块"""

import numpy as np
from typing import List, Dict, Optional


class ImpactKernels:
    """事件冲击核函数计算器"""
    
    @staticmethod
    def kernel_0(intensity: float, breadth: int) -> float:
        """
        核函数 Y_E(t)⁽⁰⁾ = I_E(t) × B_E(t)
        
        Parameters
        ----------
        intensity : float
            事件影响强度 I_E(t)
        breadth : int
            事件影响广度 B_E(t)
        
        Returns
        -------
        float
            核函数值
        """
        return intensity * breadth
    
    @staticmethod
    def kernel_1(
        ar_values: List[float],
        ar_abs_values: List[float],
        breadth: int,
        residual_stds: Dict[str, float],
        stock_codes: List[str],
        sigma_min: float = 0.005,
    ) -> float:
        """
        核函数 Y_E(t)⁽¹⁾ = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} Z_{i,t}
        其中 Z_{i,t} = |AR_{i,t}| / σ'(ε_i)，σ'(ε_i) = max(σ(ε_i), σ_min)
        
        衡量异常收益相对于其正常波动水平的"意外程度"或统计显著性。
        
        Parameters
        ----------
        ar_values : List[float]
            异常收益率列表（带符号）
        ar_abs_values : List[float]
            异常收益率绝对值列表
        breadth : int
            事件影响广度 B_E(t)
        residual_stds : Dict[str, float]
            每只股票的残差标准差 σ(ε_i)，键为股票代码
        stock_codes : List[str]
            股票代码列表，与 ar_values 顺序对应
        sigma_min : float, default=0.005
            最小噪音水平，用于稳健性处理
        
        Returns
        -------
        float
            核函数值
        """
        if breadth == 0 or len(ar_abs_values) == 0:
            return 0.0
        
        z_values = []
        for i, (ar_abs, code) in enumerate(zip(ar_abs_values, stock_codes)):
            if code in residual_stds:
                sigma_epsilon = max(residual_stds[code], sigma_min)
                z_i = ar_abs / sigma_epsilon
                z_values.append(z_i)
        
        if len(z_values) == 0:
            return 0.0
        
        return np.mean(z_values)
    
    @staticmethod
    def kernel_2(
        ar_values: List[float],
        breadth: int,
    ) -> float:
        """
        核函数 Y_E(t)⁽²⁾ = (Σ_{i∈𝒜_E(t)} AR_{i,t}) × QS_E(t)
        其中 QS_E(t) = (Q3 + Q1 - 2×Q2) / (Q3 - Q1)，若 Q3 - Q1 = 0 则 QS_E(t) = 0
        
        使用对极端值不敏感的分位数来衡量冲击分布的偏斜方向。
        
        Parameters
        ----------
        ar_values : List[float]
            异常收益率列表（带符号）
        breadth : int
            事件影响广度 B_E(t)
        
        Returns
        -------
        float
            核函数值。如果 B_t < 5，返回 0（分层回退）
        """
        # 分层回退：B_t < 5 时返回 0
        if breadth < 5:
            return 0.0
        
        if len(ar_values) == 0:
            return 0.0
        
        ar_array = np.array(ar_values)
        
        # 计算分位数
        Q1 = np.percentile(ar_array, 25)
        Q2 = np.percentile(ar_array, 50)  # 中位数
        Q3 = np.percentile(ar_array, 75)
        
        # 计算分位数偏度系数
        q_range = Q3 - Q1
        if q_range == 0:
            QS = 0.0
        else:
            QS = (Q3 + Q1 - 2 * Q2) / q_range
        
        # 计算总和
        ar_sum = np.sum(ar_array)
        
        return ar_sum * QS
    
    @staticmethod
    def kernel_3(
        ar_values: List[float],
        breadth: int,
        sigma_min_cross: float = 0.001,
    ) -> float:
        """
        核函数 Y_E(t)⁽³⁾ = Kurt_E(t)
        其中 Kurt_E(t) = (1 / B_E(t)) × Σ_{i∈𝒜_E(t)} [(AR_{i,t} - μ_t(AR)) / σ'_t(AR)]⁴
        σ'_t(AR) = max(σ_t(AR), σ_min_cross)
        
        衡量冲击分布的"肥尾性"，识别冲击是否由极少数极端离群点主导。
        
        Parameters
        ----------
        ar_values : List[float]
            异常收益率列表（带符号）
        breadth : int
            事件影响广度 B_E(t)
        sigma_min_cross : float, default=0.001
            截面最小标准差，用于稳健性处理
        
        Returns
        -------
        float
            核函数值。如果 B_t < 10，返回 0（分层回退）
        """
        # 分层回退：B_t < 10 时返回 0
        if breadth < 10:
            return 0.0
        
        if len(ar_values) == 0:
            return 0.0
        
        ar_array = np.array(ar_values)
        
        # 计算截面均值和标准差
        mu_t = np.mean(ar_array)
        sigma_t = np.std(ar_array, ddof=1)  # 样本标准差
        
        # 稳健性处理
        sigma_prime = max(sigma_t, sigma_min_cross)
        
        if sigma_prime == 0:
            return 0.0
        
        # 计算标准化后的四次方
        standardized = (ar_array - mu_t) / sigma_prime
        kurtosis = np.mean(standardized ** 4)
        
        return kurtosis
    
    @staticmethod
    def kernel_4(
        ar_values: List[float],
        breadth: int,
    ) -> float:
        """
        核函数 Y_E(t)⁽⁴⁾ = σ_t(AR) = sqrt((1 / (B_E(t)-1)) × Σ_{i∈𝒜_E(t)} (AR_{i,t} - μ_t(AR))²)
        
        衡量受影响股票反应的"一致性"。值越低，表示板块同涨同跌的协同性越强。
        
        Parameters
        ----------
        ar_values : List[float]
            异常收益率列表（带符号）
        breadth : int
            事件影响广度 B_E(t)
        
        Returns
        -------
        float
            核函数值（标准差）
        """
        if breadth <= 1 or len(ar_values) == 0:
            return 0.0
        
        ar_array = np.array(ar_values)
        
        # 计算标准差（使用样本标准差，ddof=1）
        sigma_t = np.std(ar_array, ddof=1)
        
        return sigma_t
    
    @staticmethod
    def kernel_5(
        ar_current: Dict[str, float],
        ar_previous: Dict[str, float],
        overlap_stocks: List[str],
    ) -> float:
        """
        核函数 Y_E(t)⁽⁵⁾ = Corr_i(AR_{i,t}, AR_{i,t-1})
        其中相关性在重叠股票集 𝒜_overlap(t) = 𝒜_E(t) ∩ 𝒜_E(t-1) 上计算
        
        衡量冲击模式在时间上的"惯性"或"动量"。
        
        Parameters
        ----------
        ar_current : Dict[str, float]
            当前时刻的异常收益率，键为股票代码
        ar_previous : Dict[str, float]
            前一时刻的异常收益率，键为股票代码
        overlap_stocks : List[str]
            重叠股票列表 𝒜_overlap(t)
        
        Returns
        -------
        float
            核函数值（相关系数）。如果 |𝒜_overlap| < 5，返回 0（分层回退）
        """
        # 分层回退：|𝒜_overlap| < 5 时返回 0
        if len(overlap_stocks) < 5:
            return 0.0
        
        # 提取重叠股票的AR值
        ar_t_list = []
        ar_t_minus_1_list = []
        
        for code in overlap_stocks:
            if code in ar_current and code in ar_previous:
                ar_t_val = ar_current[code]
                ar_t_minus_1_val = ar_previous[code]
                # 跳过NaN值
                if not (np.isnan(ar_t_val) or np.isnan(ar_t_minus_1_val)):
                    ar_t_list.append(ar_t_val)
                    ar_t_minus_1_list.append(ar_t_minus_1_val)
        
        if len(ar_t_list) < 2:
            return 0.0
        
        # 计算相关系数
        try:
            correlation = np.corrcoef(ar_t_list, ar_t_minus_1_list)[0, 1]
            # 如果计算失败（如方差为0），corrcoef可能返回nan
            if np.isnan(correlation):
                return 0.0
            return correlation
        except Exception:
            return 0.0
    
    @classmethod
    def calculate_all_kernels(
        cls,
        intensity: float,
        breadth: int,
        ar_values: List[float],
        ar_abs_values: List[float],
        stock_codes: List[str],
        residual_stds: Dict[str, float],
        ar_current_dict: Dict[str, float],
        ar_previous_dict: Optional[Dict[str, float]],
        sigma_min: float = 0.005,
        sigma_min_cross: float = 0.001,
    ) -> Dict[str, float]:
        """
        计算所有6个核函数
        
        Parameters
        ----------
        intensity : float
            事件影响强度 I_E(t)
        breadth : int
            事件影响广度 B_E(t)
        ar_values : List[float]
            异常收益率列表（带符号）
        ar_abs_values : List[float]
            异常收益率绝对值列表
        stock_codes : List[str]
            股票代码列表，与 ar_values 顺序对应
        residual_stds : Dict[str, float]
            每只股票的残差标准差 σ(ε_i)
        ar_current_dict : Dict[str, float]
            当前时刻的异常收益率字典（用于kernel_5）
        ar_previous_dict : Optional[Dict[str, float]]
            前一时刻的异常收益率字典（用于kernel_5），如果为None则kernel_5=0
        sigma_min : float, default=0.005
            最小噪音水平
        sigma_min_cross : float, default=0.001
            截面最小标准差
        
        Returns
        -------
        Dict[str, float]
            包含所有核函数值的字典，键为 'kernel_0' 到 'kernel_5'
        """
        kernels = {}
        
        # Kernel 0: I_E(t) × B_E(t)
        kernels['kernel_0'] = cls.kernel_0(intensity, breadth)
        
        # Kernel 1: 标准化异常收益核
        kernels['kernel_1'] = cls.kernel_1(
            ar_values, ar_abs_values, breadth, residual_stds,
            stock_codes, sigma_min
        )
        
        # Kernel 2: 分位数偏度核
        kernels['kernel_2'] = cls.kernel_2(ar_values, breadth)
        
        # Kernel 3: 峰度核
        kernels['kernel_3'] = cls.kernel_3(ar_values, breadth, sigma_min_cross)
        
        # Kernel 4: 离散度核
        kernels['kernel_4'] = cls.kernel_4(ar_values, breadth)
        
        # Kernel 5: 持续性核
        if ar_previous_dict is not None:
            # 计算重叠股票集
            overlap_stocks = [
                code for code in stock_codes
                if code in ar_current_dict and code in ar_previous_dict
            ]
            kernels['kernel_5'] = cls.kernel_5(
                ar_current_dict, ar_previous_dict, overlap_stocks
            )
        else:
            kernels['kernel_5'] = 0.0
        
        return kernels


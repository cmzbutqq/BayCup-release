"""事件特征提取模块"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


class EventFeatureExtractor:
    """事件特征提取器"""
    
    @staticmethod
    def extract_all_features(event_result_df: pd.DataFrame) -> Dict[str, float]:
        """
        提取事件的所有特征
        
        Parameters
        ----------
        event_result_df : pd.DataFrame
            事件分析结果DataFrame，需包含以下列：
            - date: 交易日期
            - intensity: 强度 I_E(t)
            - breadth: 广度 B_E(t)
            - kernel_0 到 kernel_5: 6个核函数值
        
        Returns
        -------
        Dict[str, float]
            特征字典，包含五类特征（第一到第五类）
        """
        if event_result_df.empty:
            return EventFeatureExtractor._create_empty_features()
        
        features = {}
        
        # 第一类：全局与规模特征
        L_i = len(event_result_df)  # 时间窗口长度（交易日数）
        B_E_1 = event_result_df.iloc[0]['breadth'] if 'breadth' in event_result_df.columns else 0
        cumulative_kernel_0 = event_result_df['kernel_0'].sum() if 'kernel_0' in event_result_df.columns else 0
        
        features['L_i'] = float(L_i)
        features['B_E_1'] = float(B_E_1)
        features['cumulative_kernel_0'] = float(cumulative_kernel_0)
        
        # 第二类：平均性质特征
        features['mean_intensity'] = float(event_result_df['intensity'].mean()) if 'intensity' in event_result_df.columns else 0.0
        features['mean_kernel_1'] = float(event_result_df['kernel_1'].mean()) if 'kernel_1' in event_result_df.columns else 0.0
        features['mean_kernel_2'] = float(event_result_df['kernel_2'].mean()) if 'kernel_2' in event_result_df.columns else 0.0
        features['mean_kernel_3'] = float(event_result_df['kernel_3'].mean()) if 'kernel_3' in event_result_df.columns else 0.0
        features['mean_kernel_4'] = float(event_result_df['kernel_4'].mean()) if 'kernel_4' in event_result_df.columns else 0.0
        features['mean_kernel_5'] = float(event_result_df['kernel_5'].mean()) if 'kernel_5' in event_result_df.columns else 0.0
        
        # 第三类：峰值特征
        if 'intensity' in event_result_df.columns:
            max_intensity = event_result_df['intensity'].max()
            max_intensity_idx = event_result_df['intensity'].idxmax()
            max_intensity_time_ratio = max_intensity_idx / L_i if L_i > 0 else 0.0
        else:
            max_intensity = 0.0
            max_intensity_time_ratio = 0.0
        
        if 'kernel_1' in event_result_df.columns:
            max_kernel_1 = event_result_df['kernel_1'].max()
            max_kernel_1_idx = event_result_df['kernel_1'].idxmax()
            max_kernel_1_time_ratio = max_kernel_1_idx / L_i if L_i > 0 else 0.0
        else:
            max_kernel_1 = 0.0
            max_kernel_1_time_ratio = 0.0
        
        # 半衰期：强度衰减到峰值50%所需时间
        if 'intensity' in event_result_df.columns and L_i > 0:
            peak_intensity = max_intensity
            half_intensity = peak_intensity * 0.5
            
            # 从峰值位置开始向后查找，找到第一个强度小于等于一半的位置
            t_half = L_i  # 默认值：如果找不到，则设为窗口长度
            peak_position = event_result_df['intensity'].idxmax()
            
            for idx in range(int(peak_position), len(event_result_df)):
                if event_result_df.iloc[idx]['intensity'] <= half_intensity:
                    t_half = idx - peak_position
                    break
            
            half_life_ratio = t_half / L_i if L_i > 0 else 1.0
        else:
            half_life_ratio = 1.0
        
        features['max_intensity'] = float(max_intensity)
        features['max_intensity_time_ratio'] = float(max_intensity_time_ratio)
        features['max_kernel_1'] = float(max_kernel_1)
        features['max_kernel_1_time_ratio'] = float(max_kernel_1_time_ratio)
        features['half_life_ratio'] = float(half_life_ratio)
        
        # 第四类：波动特征
        features['std_intensity'] = float(event_result_df['intensity'].std(ddof=1)) if 'intensity' in event_result_df.columns else 0.0
        
        # 离散度演化趋势：corr(kernel_4, time_index)
        if 'kernel_4' in event_result_df.columns and len(event_result_df) > 1:
            time_indices = np.arange(len(event_result_df))
            kernel_4_values = event_result_df['kernel_4'].values
            # 计算相关系数，忽略NaN
            valid_mask = ~np.isnan(kernel_4_values)
            if np.sum(valid_mask) > 1:
                correlation = np.corrcoef(time_indices[valid_mask], kernel_4_values[valid_mask])[0, 1]
                if np.isnan(correlation):
                    correlation = 0.0
            else:
                correlation = 0.0
        else:
            correlation = 0.0
        
        features['kernel_4_time_correlation'] = float(correlation)
        
        # 第五类特征
        # 5.1 强度-质量偏离度 (Intensity-Quality Deviation)
        if 'kernel_0' in event_result_df.columns and 'kernel_1' in event_result_df.columns:
            D_01 = event_result_df['kernel_0'] - event_result_df['kernel_1']
            # 计算均方误差
            features['intensity_quality_deviation'] = float((D_01 ** 2).mean())
        else:
            features['intensity_quality_deviation'] = 0.0
        
        # 5.2 不对称性稳定性 (Asymmetry Stability)
        if 'kernel_2' in event_result_df.columns and len(event_result_df) > 1:
            kernel_2_values = event_result_df['kernel_2'].values
            epsilon = 1e-6
            delta_squared_list = []
            
            for i in range(1, len(kernel_2_values)):
                prev_val = kernel_2_values[i - 1]
                curr_val = kernel_2_values[i]
                
                if not (np.isnan(prev_val) or np.isnan(curr_val)):
                    denominator = max(abs(prev_val), epsilon)
                    delta = (curr_val - prev_val) / denominator
                    delta_squared_list.append(delta ** 2)
            
            if len(delta_squared_list) > 0:
                features['asymmetry_stability'] = float(np.mean(delta_squared_list))
            else:
                features['asymmetry_stability'] = 0.0
        else:
            features['asymmetry_stability'] = 0.0
        
        # 5.3 持续性稳定性 (Persistence Stability)
        if 'kernel_5' in event_result_df.columns and len(event_result_df) > 1:
            kernel_5_values = event_result_df['kernel_5'].values
            epsilon = 1e-6
            delta_squared_list = []
            
            for i in range(1, len(kernel_5_values)):
                prev_val = kernel_5_values[i - 1]
                curr_val = kernel_5_values[i]
                
                if not (np.isnan(prev_val) or np.isnan(curr_val)):
                    denominator = max(abs(prev_val), epsilon)
                    delta = (curr_val - prev_val) / denominator
                    delta_squared_list.append(delta ** 2)
            
            if len(delta_squared_list) > 0:
                features['persistence_stability'] = float(np.mean(delta_squared_list))
            else:
                features['persistence_stability'] = 0.0
        else:
            features['persistence_stability'] = 0.0
        
        # 5.4 冲击形态非对称性 (Rise-Fall Asymmetry)
        if 'kernel_0' in event_result_df.columns and L_i > 0:
            kernel_0_values = event_result_df['kernel_0'].values
            max_kernel_0 = np.max(kernel_0_values)
            t_peak_idx = np.argmax(kernel_0_values)
            t_rise = float(t_peak_idx)
            
            # 从峰值位置向后查找，找到第一个 <= 0.5 * max 的位置
            half_max = 0.5 * max_kernel_0
            t_fall = L_i - t_rise  # 默认值：如果找不到，则为剩余时间
            
            for idx in range(int(t_peak_idx) + 1, len(kernel_0_values)):
                if kernel_0_values[idx] <= half_max:
                    t_fall = float(idx - t_peak_idx)
                    break
            
            # 计算非对称性
            if t_rise + t_fall > 0:
                features['rise_fall_asymmetry'] = float((t_fall - t_rise) / (t_rise + t_fall))
            else:
                features['rise_fall_asymmetry'] = 0.0
        else:
            features['rise_fall_asymmetry'] = 0.0
        
        # 注意：market_synchronicity 特征已从特征提取中移除
        # 原因：该特征需要 market_excess_return 列，在大多数情况下数据不可用
        # 导致该特征在所有事件中均为常数（0.0），不提供有用信息
        
        return features
    
    @staticmethod
    def _create_empty_features() -> Dict[str, float]:
        """创建空特征字典（所有特征为0或NaN）"""
        return {
            'L_i': 0.0,
            'B_E_1': 0.0,
            'cumulative_kernel_0': 0.0,
            'mean_intensity': 0.0,
            'mean_kernel_1': 0.0,
            'mean_kernel_2': 0.0,
            'mean_kernel_3': 0.0,
            'mean_kernel_4': 0.0,
            'mean_kernel_5': 0.0,
            'max_intensity': 0.0,
            'max_intensity_time_ratio': 0.0,
            'max_kernel_1': 0.0,
            'max_kernel_1_time_ratio': 0.0,
            'half_life_ratio': 1.0,
            'std_intensity': 0.0,
            'kernel_4_time_correlation': 0.0,
            'intensity_quality_deviation': 0.0,
            'asymmetry_stability': 0.0,
            'persistence_stability': 0.0,
            'rise_fall_asymmetry': 0.0,
            # 注意：market_synchronicity 已从特征列表中移除
        }
    
    @classmethod
    def extract_features_for_multiple_events(
        cls,
        events_results: Dict[int, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        为多个事件提取特征
        
        Parameters
        ----------
        events_results : Dict[int, pd.DataFrame]
            事件ID到结果DataFrame的字典
        
        Returns
        -------
        pd.DataFrame
            特征矩阵，每行对应一个事件，每列对应一个特征
        """
        features_list = []
        event_ids = []
        
        for event_id, result_df in events_results.items():
            features = cls.extract_all_features(result_df)
            features_list.append(features)
            event_ids.append(event_id)
        
        if not features_list:
            return pd.DataFrame()
        
        features_df = pd.DataFrame(features_list)
        features_df.insert(0, 'event_id', event_ids)
        
        return features_df


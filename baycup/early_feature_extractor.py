"""早期特征提取模块"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from pathlib import Path


class EarlyFeatureExtractor:
    """早期特征提取器（提取18个早期特征）"""
    
    def __init__(self, data_loader=None):
        """
        初始化早期特征提取器
        
        Parameters
        ----------
        data_loader
            数据加载器实例，用于获取市场环境数据和股票静态特征
        """
        self.data_loader = data_loader
    
    def extract_early_features(
        self,
        event_result_df: pd.DataFrame,
        event_start_date: str,
        stock_codes: Optional[List[str]] = None,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
    ) -> Dict[str, float]:
        """
        提取事件的18个早期特征（前3天数据）
        
        Parameters
        ----------
        event_result_df : pd.DataFrame
            事件分析结果DataFrame，需包含以下列：
            - date: 交易日期
            - intensity: 强度 I_E(t)
            - breadth: 广度 B_E(t)
            - kernel_1: 信号质量 Y_E(t)⁽¹⁾
            - kernel_4: 离散度 Y_E(t)⁽⁴⁾
            至少需要前3天的数据（t₀, t₀+1, t₀+2）
        event_start_date : str
            事件开始日期 (YYYY-MM-DD)，即t₀
        stock_codes : Optional[List[str]]
            股票代码列表，用于提取静态特征（F17, F18）
        market_structure_code : str, default="5"
            日市场规模统计口径编码
        interbank_maturity : str, default="1d"
            银行间拆借期限类别
        
        Returns
        -------
        Dict[str, float]
            18个特征的字典，键为F1到F18
        """
        # 确保date列是datetime类型
        df = event_result_df.copy()
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        else:
            raise ValueError("event_result_df必须包含'date'列")
        
        # 确保按日期排序
        df = df.sort_values('date').reset_index(drop=True)
        
        # 检查是否有足够的数据（至少3天）
        if len(df) < 3:
            raise ValueError(f"事件数据不足，需要至少3天数据，实际只有{len(df)}天")
        
        # 提取前3天数据
        df_early = df.head(3).copy()
        
        # 确保event_start_date是datetime类型
        t0 = pd.to_datetime(event_start_date)
        first_data_date = df_early.iloc[0]['date']
        
        # 处理日期不匹配的情况
        if first_data_date != t0:
            # 计算日期差异
            date_diff = (first_data_date - t0).days
            
            # 判断t₀是否为非交易日（周末或节假日）
            # 如果数据第一行日期在t₀之后，且差异在合理范围内（1-3天），说明t₀可能是非交易日
            if date_diff > 0 and date_diff <= 3:
                # 检查t₀是否为周末
                t0_weekday = t0.weekday()  # 0=Monday, 6=Sunday
                is_weekend = t0_weekday >= 5  # Saturday or Sunday
                
                if is_weekend:
                    # t₀是周末，使用下一个交易日（数据第一行）作为实际的"第一天"
                    actual_t0 = first_data_date
                    print(f"信息: 事件开始日期 {t0.date()} 是{t0.strftime('%A')}（非交易日），"
                          f"使用下一个交易日 {actual_t0.date()} 作为实际的t₀")
                else:
                    # t₀可能是节假日，使用数据第一行作为实际的"第一天"
                    actual_t0 = first_data_date
                    print(f"信息: 事件开始日期 {t0.date()} 可能是非交易日（节假日），"
                          f"使用下一个交易日 {actual_t0.date()} 作为实际的t₀（日期差异：{date_diff}天）")
            else:
                # 日期差异过大或为负，可能是数据问题，但继续使用数据第一行
                actual_t0 = first_data_date
                print(f"警告: 第一行日期 {first_data_date.date()} 与事件开始日期 {t0.date()} 不匹配"
                      f"（差异：{date_diff}天），使用数据第一行日期作为实际的t₀")
        else:
            # 日期匹配，使用原始t₀
            actual_t0 = t0
        
        # 注意：后续所有特征提取都基于数据中的实际日期，而不是理论上的t₀
        # 这确保了特征提取使用的是真实的交易数据
        
        features = {}
        
        # ========== 类别一：初始冲击快照（T=1即可获得）==========
        # F1: Initial Intensity
        features['F1'] = float(df_early.iloc[0]['intensity']) if 'intensity' in df_early.columns else float('nan')
        
        # F2: Initial Breadth
        features['F2'] = float(df_early.iloc[0]['breadth']) if 'breadth' in df_early.columns else float('nan')
        
        # F3: Initial Signal Quality
        features['F3'] = float(df_early.iloc[0]['kernel_1']) if 'kernel_1' in df_early.columns else float('nan')
        
        # F4: Initial Dispersion
        features['F4'] = float(df_early.iloc[0]['kernel_4']) if 'kernel_4' in df_early.columns else float('nan')
        
        # F5: Initial Skewness Proxy (QS_E(t₀))
        # 注意：QS_E(t₀) 可能对应 kernel_2（分位数偏度核）
        features['F5'] = float(df_early.iloc[0]['kernel_2']) if 'kernel_2' in df_early.columns else float('nan')
        
        # ========== 类别二：早期动态演化（T=3时可获得）==========
        if len(df_early) >= 2:
            # F6: Intensity Growth Rate
            i_t0 = df_early.iloc[0]['intensity'] if 'intensity' in df_early.columns else 0
            i_t1 = df_early.iloc[1]['intensity'] if 'intensity' in df_early.columns and len(df_early) > 1 else 0
            if i_t0 != 0:
                features['F6'] = float((i_t1 - i_t0) / i_t0)
            else:
                features['F6'] = float('nan')
            
            # F7: Breadth Expansion
            b_t0 = df_early.iloc[0]['breadth'] if 'breadth' in df_early.columns else 0
            b_t1 = df_early.iloc[1]['breadth'] if 'breadth' in df_early.columns and len(df_early) > 1 else 0
            features['F7'] = float(b_t1 - b_t0)
            
            # F8: Signal Quality Stability
            k1_t0 = df_early.iloc[0]['kernel_1'] if 'kernel_1' in df_early.columns else 0
            k1_t1 = df_early.iloc[1]['kernel_1'] if 'kernel_1' in df_early.columns and len(df_early) > 1 else 0
            features['F8'] = float(k1_t1 - k1_t0)
        else:
            features['F6'] = float('nan')
            features['F7'] = float('nan')
            features['F8'] = float('nan')
        
        # F9: Early Average Intensity
        if 'intensity' in df_early.columns:
            features['F9'] = float(df_early['intensity'].mean())
        else:
            features['F9'] = float('nan')
        
        # F10: Early Intensity Volatility
        if 'intensity' in df_early.columns:
            features['F10'] = float(df_early['intensity'].std())
        else:
            features['F10'] = float('nan')
        
        # ========== 类别三：事件发生期的市场环境（T=0即可获得）==========
        if self.data_loader is not None:
            try:
                market_env = self.data_loader.get_market_environment(
                    target_date=event_start_date,
                    market_structure_code=market_structure_code,
                    interbank_maturity=interbank_maturity,
                )
                # F11: VIX at t₀
                features['F11'] = market_env['VIX']
                # F12: 市场整体换手率
                features['F12'] = market_env['TurnoverRate']
                # F13: 市场平均市盈率
                features['F13'] = market_env['AvgPE']
            except Exception as e:
                print(f"警告: 无法获取市场环境数据: {e}")
                features['F11'] = float('nan')
                features['F12'] = float('nan')
                features['F13'] = float('nan')
        else:
            features['F11'] = float('nan')
            features['F12'] = float('nan')
            features['F13'] = float('nan')
        
        # ========== 类别四：互动与比例型特征 ==========
        # F14: 早期信号纯度
        if features['F1'] != 0 and not np.isnan(features['F1']):
            features['F14'] = float(features['F3'] / features['F1'])
        else:
            features['F14'] = float('nan')
        
        # F15: 强度-离散度比
        if features['F4'] != 0 and not np.isnan(features['F4']):
            features['F15'] = float(features['F1'] / features['F4'])
        else:
            features['F15'] = float('nan')
        
        # F16: 龙头股主导性
        # 注意：需要max(|AR_{i, t₀}|)，这需要原始AR数据
        # 由于事件分析结果中可能没有保存原始AR数据，这里使用替代方法
        # 如果kernel_1（信号质量）高，可能意味着有极端AR值
        # 或者可以尝试从其他数据源获取
        # 暂时使用一个基于强度的估计值
        if features['F1'] != 0 and not np.isnan(features['F1']):
            # 使用kernel_1作为信号强度的代理，估计最大AR
            # 这是一个简化的估计，实际应用中需要原始AR数据
            estimated_max_ar = features['F3'] * 2.0  # 简化的估计
            features['F16'] = float(estimated_max_ar / features['F1'])
        else:
            features['F16'] = float('nan')
        
        # ========== 类别五：成分股静态特征 ==========
        if self.data_loader is not None and stock_codes is not None:
            try:
                stock_features = self.data_loader.get_stock_static_features(
                    stock_codes=stock_codes,
                    reference_date=event_start_date,
                )
                # F17: 平均市值
                features['F17'] = stock_features['AvgMarketCap']
                # F18: 平均估值水平（平均P/E Ratio）
                features['F18'] = stock_features['AvgPE']
            except Exception as e:
                print(f"警告: 无法获取股票静态特征: {e}")
                features['F17'] = float('nan')
                features['F18'] = float('nan')
        else:
            features['F17'] = float('nan')
            features['F18'] = float('nan')
        
        return features
    
    def extract_features_batch(
        self,
        events_dict: Dict[int, pd.DataFrame],
        events_info: Dict[int, Dict],
        data_loader=None,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
    ) -> pd.DataFrame:
        """
        批量提取多个事件的早期特征
        
        Parameters
        ----------
        events_dict : Dict[int, pd.DataFrame]
            事件ID到事件分析结果DataFrame的字典
        events_info : Dict[int, Dict]
            事件信息字典，键为事件ID，值为包含以下键的字典：
            - event_start_date: 事件开始日期
            - stock_codes: 股票代码列表
        data_loader
            数据加载器实例（如果为None，使用self.data_loader）
        market_structure_code : str, default="5"
            日市场规模统计口径编码
        interbank_maturity : str, default="1d"
            银行间拆借期限类别
        
        Returns
        -------
        pd.DataFrame
            特征矩阵，每行一个事件，每列一个特征（F1到F18）
        """
        if data_loader is None:
            data_loader = self.data_loader
        
        # 创建临时提取器实例
        extractor = EarlyFeatureExtractor(data_loader=data_loader)
        
        all_features = []
        event_ids = []
        
        for event_id, event_df in events_dict.items():
            if event_id not in events_info:
                print(f"警告: 事件 {event_id} 缺少事件信息，跳过")
                continue
            
            event_info = events_info[event_id]
            event_start_date = event_info.get('event_start_date')
            stock_codes = event_info.get('stock_codes')
            
            if event_start_date is None:
                print(f"警告: 事件 {event_id} 缺少event_start_date，跳过")
                continue
            
            try:
                features = extractor.extract_early_features(
                    event_result_df=event_df,
                    event_start_date=event_start_date,
                    stock_codes=stock_codes,
                    market_structure_code=market_structure_code,
                    interbank_maturity=interbank_maturity,
                )
                all_features.append(features)
                event_ids.append(event_id)
            except Exception as e:
                print(f"警告: 提取事件 {event_id} 的特征失败: {e}")
                continue
        
        # 构建特征矩阵
        if not all_features:
            raise ValueError("没有成功提取任何特征")
        
        feature_df = pd.DataFrame(all_features, index=event_ids)
        feature_df.index.name = 'event_id'
        
        # 确保列按F1到F18排序
        feature_cols = [f'F{i}' for i in range(1, 19)]
        existing_cols = [col for col in feature_cols if col in feature_df.columns]
        feature_df = feature_df[existing_cols]
        
        return feature_df


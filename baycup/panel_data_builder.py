"""面板数据构建模块"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .data_loader import DataLoader
from .data_preprocessor import DataPreprocessor
from .portfolio_builder import PortfolioBuilder


class PanelDataBuilder:
    """面板数据构建器"""
    
    def __init__(
        self,
        data_loader: Optional[DataLoader] = None,
        portfolio_builder: Optional[PortfolioBuilder] = None,
    ):
        """
        初始化面板数据构建器
        
        Parameters
        ----------
        data_loader : Optional[DataLoader]
            数据加载器，如果为None则创建默认实例
        portfolio_builder : Optional[PortfolioBuilder]
            投资组合构建器，如果为None则创建默认实例
        """
        self.data_loader = data_loader or DataLoader()
        self.portfolio_builder = portfolio_builder or PortfolioBuilder()
        self.preprocessor = DataPreprocessor()
    
    def load_clustering_results(
        self,
        clustering_results_path: str,
    ) -> pd.DataFrame:
        """
        加载聚类结果
        
        Parameters
        ----------
        clustering_results_path : str
            聚类结果CSV文件路径
        
        Returns
        -------
        pd.DataFrame
            包含 event_id 和 cluster_label 的DataFrame
        """
        path = Path(clustering_results_path)
        if not path.exists():
            raise FileNotFoundError(f"聚类结果文件不存在: {clustering_results_path}")
        
        df = pd.read_csv(path, encoding='utf-8-sig')
        
        # 验证必需的列
        required_cols = ['event_id', 'cluster_label']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"聚类结果文件缺少必需的列: {missing_cols}")
        
        return df[['event_id', 'cluster_label']].copy()
    
    def load_event_features_from_csv(
        self,
        events_dir: str,
        event_ids: Optional[List[int]] = None,
    ) -> Dict[int, pd.DataFrame]:
        """
        从第一问结果加载事件特征
        
        Parameters
        ----------
        events_dir : str
            事件结果目录路径
        event_ids : Optional[List[int]]
            要加载的事件ID列表，如果为None则加载所有事件
        
        Returns
        -------
        Dict[int, pd.DataFrame]
            事件ID到特征DataFrame的字典
            每个DataFrame包含：date, intensity, breadth, kernel_0 到 kernel_5
        """
        events_dir_path = Path(events_dir)
        if not events_dir_path.exists():
            raise FileNotFoundError(f"事件结果目录不存在: {events_dir}")
        
        events_dict = {}
        
        # 查找所有event_*.csv文件
        pattern = re.compile(r'event_(\d+)_\d+\.csv')
        
        for csv_file in events_dir_path.glob('event_*.csv'):
            match = pattern.match(csv_file.name)
            if match:
                event_id = int(match.group(1))
                
                # 如果指定了事件ID列表，进行过滤
                if event_ids is not None and event_id not in event_ids:
                    continue
                
                try:
                    df = pd.read_csv(csv_file, encoding='utf-8-sig')
                    # 确保date列是datetime类型
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                    events_dict[event_id] = df
                except Exception as e:
                    print(f"警告: 加载事件 {event_id} 失败 ({csv_file.name}): {e}")
                    continue
        
        return events_dict
    
    def load_events_from_json(
        self,
        json_path: str,
    ) -> List[Tuple[int, str, str, List[str], str]]:
        """
        从JSON文件加载事件信息
        
        Parameters
        ----------
        json_path : str
            events.json文件路径
        
        Returns
        -------
        List[Tuple[int, str, str, List[str], str]]
            事件列表，每个元素为 (event_id, start_date, end_date, stock_codes, description)
        """
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"事件JSON文件不存在: {json_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            events = json.load(f)
        
        result = []
        for idx, event in enumerate(events, start=1):
            if len(event) >= 4:
                start_date, end_date, stock_codes, description = event[0], event[1], event[2], event[3]
                result.append((idx, start_date, end_date, stock_codes, description))
        
        return result
    
    def build_portfolio_returns_for_event(
        self,
        event_id: int,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
        portfolio_type: str = 'equal_weight',
    ) -> pd.DataFrame:
        """
        为单个事件构建投资组合收益率
        
        Parameters
        ----------
        event_id : int
            事件ID
        stock_codes : List[str]
            股票代码列表
        start_date : str
            事件开始日期
        end_date : str
            事件结束日期
        portfolio_type : str, default='equal_weight'
            投资组合类型：
            - 'equal_weight': 等权重投资组合（默认）
            - 'absolute_return': 绝对收益率投资组合
        
        Returns
        -------
        pd.DataFrame
            投资组合收益率时间序列，包含 date, portfolio_return, n_stocks
        """
        # 加载股票数据
        stock_data = self.data_loader.load_stock_data(
            stock_codes=stock_codes,
            start_date=start_date,
            end_date=end_date,
        )
        
        # 计算收益率
        stock_data_with_returns = self.preprocessor.calculate_returns(
            stock_data,
            price_col='close'
        )
        
        # 根据投资组合类型选择构建方法
        if portfolio_type == 'absolute_return':
            portfolio = self.portfolio_builder.build_absolute_return_portfolio_for_event(
                stock_returns=stock_data_with_returns,
                event_start_date=start_date,
                event_end_date=end_date,
                date_col='time',
                code_col='code',
                return_col='returns',
            )
        elif portfolio_type == 'equal_weight':
            portfolio = self.portfolio_builder.build_portfolio_for_event(
                stock_returns=stock_data_with_returns,
                event_start_date=start_date,
                event_end_date=end_date,
                date_col='time',
                code_col='code',
                return_col='returns',
            )
        else:
            raise ValueError(
                f"不支持的投资组合类型: {portfolio_type}。"
                f"支持的类型: 'equal_weight', 'absolute_return'"
            )
        
        # 添加事件ID
        portfolio['Event_ID'] = event_id
        
        return portfolio
    
    def align_market_indicators(
        self,
        panel_data: pd.DataFrame,
        market_structure_data: pd.DataFrame,
        interbank_lending_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        按日期对齐市场指标
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Date 列
        market_structure_data : pd.DataFrame
            日市场规模统计数据，包含 TradingDate, AvgPE, TurnoverRate1
        interbank_lending_data : pd.DataFrame
            银行间拆借数据，包含 TradingDate, DailyRate, PanicEmotion
        
        Returns
        -------
        pd.DataFrame
            添加了市场指标的面板数据
        """
        df = panel_data.copy()
        
        # 确保Date列是datetime类型
        df['Date'] = pd.to_datetime(df['Date'])
        
        # 合并日市场规模统计数据
        df = pd.merge(
            df,
            market_structure_data[['TradingDate', 'AvgPE', 'TurnoverRate1']],
            left_on='Date',
            right_on='TradingDate',
            how='left',
        )
        df = df.drop(columns=['TradingDate'])
        
        # 合并银行间拆借数据
        df = pd.merge(
            df,
            interbank_lending_data[['TradingDate', 'DailyRate', 'PanicEmotion']],
            left_on='Date',
            right_on='TradingDate',
            how='left',
        )
        df = df.drop(columns=['TradingDate'])
        
        # 前向填充缺失值
        market_cols = ['AvgPE', 'TurnoverRate1', 'DailyRate', 'PanicEmotion']
        for col in market_cols:
            if col in df.columns:
                df[col] = df[col].ffill()
        
        return df
    
    @staticmethod
    def generate_jump_dummy(
        panel_data: pd.DataFrame,
        event_id_col: str = 'Event_ID',
    ) -> pd.Series:
        """
        生成JumpDummy变量
        
        当时间点是新事件的第一天时，JumpDummy=1；否则为0
        整个面板数据的第一行，JumpDummy=0
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID 列，且数据已按时间和事件排序
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.Series
            JumpDummy变量序列
        """
        df = panel_data.copy()
        
        # 识别事件边界：当前行的Event_ID与前一行不同
        df['prev_event_id'] = df[event_id_col].shift(1)
        df['is_new_event'] = (df[event_id_col] != df['prev_event_id']) & (df['prev_event_id'].notna())
        
        # 生成JumpDummy：新事件第一天为1，其他为0
        jump_dummy = df['is_new_event'].astype(int)
        
        # 第一行（整个面板数据的开始）设为0
        jump_dummy.iloc[0] = 0
        
        return jump_dummy
    
    @staticmethod
    def center_portfolio_returns_by_event(
        panel_data: pd.DataFrame,
        return_col: str = 'Portfolio_Return',
        event_id_col: str = 'Event_ID',
        preserve_original: bool = True,
    ) -> pd.DataFrame:
        """
        对绝对收益率投资组合序列进行中心化处理（按Event_ID分组去均值）
        
        根据建模.md (594-597)的要求，对绝对收益率序列按事件分组进行去均值处理，
        确保每个事件的序列均值为0，满足GARCH模型对残差均值为零的要求。
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含Portfolio_Return和Event_ID列
        return_col : str, default='Portfolio_Return'
            收益率列名
        event_id_col : str, default='Event_ID'
            事件ID列名，用于分组
        preserve_original : bool, default=True
            是否保留原始序列（中心化前）
            如果为True，将原始值保存到{return_col}_Original列
        
        Returns
        -------
        pd.DataFrame
            处理后的面板数据，Portfolio_Return列已中心化
            如果preserve_original=True，包含Portfolio_Return_Original列
        
        Raises
        ------
        ValueError
            如果必需的列不存在
        """
        df = panel_data.copy()
        
        # 验证必需的列是否存在
        if return_col not in df.columns:
            raise ValueError(f"缺少必需的列: {return_col}")
        if event_id_col not in df.columns:
            raise ValueError(f"缺少必需的列: {event_id_col}")
        
        # 保留原始序列（如果需要）
        if preserve_original:
            original_col = f"{return_col}_Original"
            df[original_col] = df[return_col].copy()
        
        # 按Event_ID分组，对每个事件内部进行去均值处理
        # 使用transform确保保持原始索引和顺序
        df[return_col] = df.groupby(event_id_col)[return_col].transform(
            lambda x: x - x.mean()
        )
        
        return df
    
    def build_panel_data(
        self,
        events_json_path: str,
        clustering_results_path: str,
        events_dir: str,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        portfolio_type: str = 'equal_weight',
        center_absolute_returns: bool = True,
        demean_groupby_column: str = 'Event_ID',
        preserve_original_returns: bool = True,
    ) -> Dict[int, pd.DataFrame]:
        """
        构建面板数据
        
        流程：
        1. 按聚类类别分组事件
        2. 对每个事件，构建投资组合收益率
        3. 纵向拼接同一类别下的所有事件数据块
        4. 生成JumpDummy变量
        5. 整合事件特征（强度序列、核函数序列）
        6. 整合市场环境指标
        7. 如果portfolio_type='absolute_return'且center_absolute_returns=True，进行中心化处理（去均值）
        
        Parameters
        ----------
        events_json_path : str
            events.json文件路径
        clustering_results_path : str
            聚类结果CSV文件路径
        events_dir : str
            第一问结果目录路径
        market_structure_code : str, default="11"
            日市场规模统计口径编码（"11"表示沪深股票）
        interbank_maturity : str, default="1d"
            银行间拆借期限类别
        start_date : Optional[str]
            开始日期（用于加载市场数据）
        end_date : Optional[str]
            结束日期（用于加载市场数据）
        portfolio_type : str, default='equal_weight'
            投资组合类型：
            - 'equal_weight': 等权重投资组合（默认）
            - 'absolute_return': 绝对收益率投资组合
        center_absolute_returns : bool, default=True
            是否对绝对收益率序列进行中心化处理（去均值）
            簇1强制要求：必须启用（默认True），以满足GARCH模型对残差均值为零的要求
            只对portfolio_type='absolute_return'时生效
        demean_groupby_column : str, default='Event_ID'
            中心化处理的分组列名
            簇1强制要求：必须使用'Event_ID'（默认值），按事件分组进行去均值
        preserve_original_returns : bool, default=True
            是否保留原始绝对收益率序列（中心化前）
            如果为True，将原始值保存到Portfolio_Return_Original列，便于对比分析
        
        Returns
        -------
        Dict[int, pd.DataFrame]
            按聚类类别组织的面板数据字典
            每个DataFrame包含：
            - Index: 连续索引（0, 1, 2, ...）
            - Event_ID: 事件标识符
            - Date: 原始交易日期
            - Cluster_Label: 聚类标签
            - Portfolio_Return: 组合收益率（如果portfolio_type='absolute_return'且center_absolute_returns=True，已中心化处理）
            - Portfolio_Return_Original: 原始绝对收益率序列（如果preserve_original_returns=True且进行了中心化处理）
            - JumpDummy: 断点虚拟变量
            - Event_Intensity: 事件强度 I_E(t)
            - Kernel_0 到 Kernel_5: 核函数序列
            - AvgPE, TurnoverRate1: 市场指标
            - PanicEmotion: 恐慌情绪指标
            
            注意：
            - 如果portfolio_type='absolute_return'且center_absolute_returns=True，Portfolio_Return列已按Event_ID分组进行中心化处理（去均值）
            - 每个Event_ID分组的Portfolio_Return均值应为0，满足GARCH模型要求
            - 如果preserve_original_returns=True，原始序列保存在Portfolio_Return_Original列
        """
        # 1. 加载聚类结果
        clustering_df = self.load_clustering_results(clustering_results_path)
        
        # 2. 加载事件信息
        events_list = self.load_events_from_json(events_json_path)
        
        # 3. 加载第一问结果（事件特征）
        event_ids = clustering_df['event_id'].tolist()
        events_features = self.load_event_features_from_csv(events_dir, event_ids=event_ids)
        
        # 4. 加载市场环境数据
        # 确定日期范围
        if start_date is None or end_date is None:
            # 从事件列表中确定日期范围
            all_dates = []
            for _, start, end, _, _ in events_list:
                all_dates.extend([start, end])
            if all_dates:
                start_date = min(all_dates)
                end_date = max(all_dates)
        
        market_structure_data = self.data_loader.load_market_structure_data(
            data_sgn_code=market_structure_code,
            start_date=start_date,
            end_date=end_date,
        )
        
        interbank_lending_data = self.data_loader.load_interbank_lending_data(
            maturity=interbank_maturity,
            start_date=start_date,
            end_date=end_date,
            include_panic_emotion=True,
        )
        
        # 5. 按聚类类别构建面板数据
        panel_data_by_cluster = {}
        
        for cluster_label in sorted(clustering_df['cluster_label'].unique()):
            # 获取该聚类类别的事件ID
            cluster_event_ids = clustering_df[
                clustering_df['cluster_label'] == cluster_label
            ]['event_id'].tolist()
            
            # 构建该类别下所有事件的面板数据
            cluster_panel_list = []
            
            for event_id in cluster_event_ids:
                # 查找事件信息
                event_info = None
                for eid, start, end, stocks, desc in events_list:
                    if eid == event_id:
                        event_info = (start, end, stocks, desc)
                        break
                
                if event_info is None:
                    print(f"警告: 未找到事件 {event_id} 的信息，跳过")
                    continue
                
                start_date_event, end_date_event, stock_codes, _ = event_info
                
                # 构建投资组合收益率
                try:
                    portfolio = self.build_portfolio_returns_for_event(
                        event_id=event_id,
                        stock_codes=stock_codes,
                        start_date=start_date_event,
                        end_date=end_date_event,
                        portfolio_type=portfolio_type,
                    )
                except Exception as e:
                    print(f"警告: 构建事件 {event_id} 的投资组合失败: {e}，跳过")
                    continue
                
                # 整合事件特征
                if event_id in events_features:
                    features_df = events_features[event_id].copy()
                    features_df['date'] = pd.to_datetime(features_df['date'])
                    
                    # 合并特征
                    portfolio = pd.merge(
                        portfolio,
                        features_df[['date', 'intensity', 'kernel_0', 'kernel_1', 'kernel_2', 'kernel_3', 'kernel_4', 'kernel_5']],
                        on='date',
                        how='left',
                    )
                    
                    # 重命名列
                    portfolio = portfolio.rename(columns={
                        'intensity': 'Event_Intensity',
                        'kernel_0': 'Kernel_0',
                        'kernel_1': 'Kernel_1',
                        'kernel_2': 'Kernel_2',
                        'kernel_3': 'Kernel_3',
                        'kernel_4': 'Kernel_4',
                        'kernel_5': 'Kernel_5',
                        'date': 'Date',
                        'portfolio_return': 'Portfolio_Return',
                    })
                else:
                    print(f"警告: 未找到事件 {event_id} 的特征数据")
                    portfolio = portfolio.rename(columns={
                        'date': 'Date',
                        'portfolio_return': 'Portfolio_Return',
                    })
                    # 添加空的特征列
                    for col in ['Event_Intensity', 'Kernel_0', 'Kernel_1', 'Kernel_2', 'Kernel_3', 'Kernel_4', 'Kernel_5']:
                        portfolio[col] = np.nan
                
                # 添加聚类标签
                portfolio['Cluster_Label'] = cluster_label
                
                cluster_panel_list.append(portfolio)
            
            if not cluster_panel_list:
                print(f"警告: 聚类类别 {cluster_label} 没有有效的事件数据")
                continue
            
            # 纵向拼接该类别下的所有事件数据块
            cluster_panel = pd.concat(cluster_panel_list, ignore_index=True)
            
            # 按时间和事件排序
            cluster_panel = cluster_panel.sort_values(['Event_ID', 'Date']).reset_index(drop=True)
            
            # 生成连续索引
            cluster_panel['Index'] = range(len(cluster_panel))
            
            # 生成JumpDummy变量
            cluster_panel['JumpDummy'] = self.generate_jump_dummy(cluster_panel)
            
            # 整合市场环境指标
            cluster_panel = self.align_market_indicators(
                cluster_panel,
                market_structure_data,
                interbank_lending_data,
            )
            
            # 如果使用绝对收益率投资组合且需要中心化处理
            if portfolio_type == 'absolute_return' and center_absolute_returns:
                print(f"  对聚类类别 {cluster_label} 的绝对收益率序列进行中心化处理（按{demean_groupby_column}分组去均值）...")
                cluster_panel = self.center_portfolio_returns_by_event(
                    cluster_panel,
                    return_col='Portfolio_Return',
                    event_id_col=demean_groupby_column,
                    preserve_original=preserve_original_returns,
                )
                
                # 验证中心化处理结果
                if preserve_original_returns and 'Portfolio_Return_Original' in cluster_panel.columns:
                    print(f"    已保留原始序列到Portfolio_Return_Original列")
                
                # 验证每个事件的均值是否接近0
                for event_id in cluster_panel[demean_groupby_column].unique():
                    event_data = cluster_panel[cluster_panel[demean_groupby_column] == event_id]
                    event_mean = event_data['Portfolio_Return'].mean()
                    if abs(event_mean) > 1e-10:
                        print(f"    警告: 事件 {event_id} 中心化后均值不为0: {event_mean:.2e}")
                    else:
                        print(f"    事件 {event_id} 中心化成功（均值: {event_mean:.2e}）")
            
            # 重新排列列的顺序
            column_order = [
                'Index', 'Event_ID', 'Date', 'Cluster_Label',
                'Portfolio_Return', 'JumpDummy',
                'Event_Intensity', 'Kernel_0', 'Kernel_1', 'Kernel_2', 'Kernel_3', 'Kernel_4', 'Kernel_5',
                'AvgPE', 'TurnoverRate1', 'DailyRate', 'PanicEmotion',
                'n_stocks',  # 保留n_stocks列作为参考
            ]
            
            # 如果保留了原始序列，添加到列顺序中
            if preserve_original_returns and 'Portfolio_Return_Original' in cluster_panel.columns:
                column_order.insert(column_order.index('Portfolio_Return') + 1, 'Portfolio_Return_Original')
            
            # 只保留存在的列
            available_cols = [col for col in column_order if col in cluster_panel.columns]
            cluster_panel = cluster_panel[available_cols]
            
            panel_data_by_cluster[cluster_label] = cluster_panel
        
        return panel_data_by_cluster
    
    def load_global_features(
        self,
        features_csv_path: Optional[str] = None,
        events_dir: Optional[str] = None,
        event_ids: Optional[List[int]] = None,
    ) -> Dict[int, Dict[str, float]]:
        """
        加载全局特征（如B_E_1等）
        
        优先从特征矩阵CSV加载，如果没有则从事件序列数据直接计算
        
        Parameters
        ----------
        features_csv_path : Optional[str]
            第二轮分析的特征矩阵CSV文件路径（如 output/second_round/features.csv）
            如果提供，则从该文件加载
        events_dir : Optional[str]
            事件结果目录路径，如果features_csv_path未提供，则从此目录的事件序列数据计算
        event_ids : Optional[List[int]]
            要加载的事件ID列表，如果为None则加载所有事件
        
        Returns
        -------
        Dict[int, Dict[str, float]]
            事件ID到全局特征字典的映射
            特征字典包含：B_E_1, L_i, cumulative_kernel_0 等
        """
        global_features = {}
        
        # 方法1：从特征矩阵CSV加载
        if features_csv_path is not None:
            path = Path(features_csv_path)
            if path.exists():
                try:
                    features_df = pd.read_csv(path, encoding='utf-8-sig')
                    if 'event_id' in features_df.columns:
                        for _, row in features_df.iterrows():
                            event_id = int(row['event_id'])
                            if event_ids is not None and event_id not in event_ids:
                                continue
                            # 提取全局特征（B_E_1, L_i等）
                            global_features[event_id] = {
                                'B_E_1': float(row.get('B_E_1', 0.0)),
                                'L_i': float(row.get('L_i', 0.0)),
                                'cumulative_kernel_0': float(row.get('cumulative_kernel_0', 0.0)),
                            }
                        return global_features
                except Exception as e:
                    print(f"警告: 从特征矩阵CSV加载失败: {e}，尝试从事件序列数据计算")
        
        # 方法2：从事件序列数据直接计算
        if events_dir is not None:
            events_features = self.load_event_features_from_csv(events_dir, event_ids=event_ids)
            for event_id, event_df in events_features.items():
                if 'breadth' in event_df.columns and len(event_df) > 0:
                    global_features[event_id] = {
                        'B_E_1': float(event_df.iloc[0]['breadth']) if not pd.isna(event_df.iloc[0]['breadth']) else 0.0,
                        'L_i': float(len(event_df)),
                        'cumulative_kernel_0': float(event_df['kernel_0'].sum()) if 'kernel_0' in event_df.columns else 0.0,
                    }
        
        return global_features
    
    @staticmethod
    def add_lag_variables(
        panel_data: pd.DataFrame,
        var_name: str = 'Event_Intensity',
        lag: int = 1,
        event_id_col: str = 'Event_ID',
    ) -> pd.Series:
        """
        为每个事件单独生成滞后变量（事件边界处为0）
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID 列和 var_name 列
        var_name : str, default='Event_Intensity'
            要生成滞后变量的列名
        lag : int, default=1
            滞后阶数
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.Series
            滞后变量序列，每个事件的第一天为0
        """
        df = panel_data.copy()
        lag_var_name = f'{var_name}_Lag{lag}'
        lag_series = pd.Series(index=df.index, dtype=float)
        
        # 按Event_ID分组，为每个事件单独生成滞后变量
        for event_id, group in df.groupby(event_id_col):
            group_indices = group.index
            if var_name in group.columns:
                # 获取该事件的原始变量值
                var_values = group[var_name].values
                
                # 生成滞后变量：第一天为0，后续为滞后值
                lag_values = np.zeros(len(var_values))
                if len(var_values) > lag:
                    lag_values[lag:] = var_values[:-lag]
                
                lag_series.loc[group_indices] = lag_values
            else:
                lag_series.loc[group_indices] = 0.0
        
        return lag_series
    
    @staticmethod
    def add_moving_average(
        panel_data: pd.DataFrame,
        var_name: str = 'Event_Intensity',
        window: int = 3,
        event_id_col: str = 'Event_ID',
    ) -> pd.Series:
        """
        为每个事件单独计算移动平均（不跨事件边界）
        
        边界处理：
        - 第1天：原值
        - 第2天：前2天平均
        - 第3天及以后：window日移动平均
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID 列和 var_name 列
        var_name : str, default='Event_Intensity'
            要计算移动平均的列名
        window : int, default=3
            移动平均窗口大小
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.Series
            移动平均序列，每个事件单独计算
        """
        df = panel_data.copy()
        ma_var_name = f'{var_name}_MA{window}'
        ma_series = pd.Series(index=df.index, dtype=float)
        
        # 按Event_ID分组，为每个事件单独计算移动平均
        for event_id, group in df.groupby(event_id_col):
            group_indices = group.index
            if var_name in group.columns:
                var_values = group[var_name].values
                ma_values = np.zeros(len(var_values))
                
                # 边界处理
                for i in range(len(var_values)):
                    if i == 0:
                        # 第1天：原值
                        ma_values[i] = var_values[i]
                    elif i == 1:
                        # 第2天：前2天平均
                        ma_values[i] = np.mean(var_values[:2])
                    else:
                        # 第3天及以后：window日移动平均
                        start_idx = max(0, i - window + 1)
                        ma_values[i] = np.mean(var_values[start_idx:i+1])
                
                ma_series.loc[group_indices] = ma_values
            else:
                ma_series.loc[group_indices] = 0.0
        
        return ma_series
    
    @staticmethod
    def add_time_decay(
        panel_data: pd.DataFrame,
        event_id_col: str = 'Event_ID',
    ) -> pd.Series:
        """
        计算时间衰减变量 time_decay = 1 / (t - t₀ + 1)
        
        基于事件窗口内的相对时间位置（每个事件的第一天t₀=0）
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID 列
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.Series
            时间衰减变量序列
        """
        df = panel_data.copy()
        time_decay_series = pd.Series(index=df.index, dtype=float)
        
        # 按Event_ID分组，为每个事件单独计算时间衰减
        for event_id, group in df.groupby(event_id_col):
            group_indices = group.index
            n_days = len(group)
            
            # 计算时间衰减：t从0开始，所以 time_decay = 1 / (t + 1)
            time_decay_values = 1.0 / (np.arange(n_days) + 1)
            time_decay_series.loc[group_indices] = time_decay_values
        
        return time_decay_series
    
    def add_interaction_terms(
        self,
        panel_data: pd.DataFrame,
        cluster_label: int,
        global_features: Optional[Dict[int, Dict[str, float]]] = None,
        event_id_col: str = 'Event_ID',
    ) -> pd.DataFrame:
        """
        根据事件簇类别生成交互项
        
        簇1：Interaction_1 = Event_Intensity * PanicEmotion
            Interaction_2 = Event_Intensity * TurnoverRate
        簇2：Interaction_3 = Event_Intensity * AvgPE
            Interaction_4 = B_E_1 * time_decay
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含 Event_ID, Event_Intensity 列
            簇1需要：PanicEmotion, TurnoverRate1
            簇2需要：AvgPE, time_decay（需要先调用add_time_decay）
        cluster_label : int
            事件簇标签（1或2）
        global_features : Optional[Dict[int, Dict[str, float]]]
            全局特征字典，用于获取B_E_1（簇2需要）
        event_id_col : str, default='Event_ID'
            事件ID列名
        
        Returns
        -------
        pd.DataFrame
            添加了交互项的面板数据
        """
        df = panel_data.copy()
        
        if cluster_label == 1:
            # 簇1：舆情与主题炒作事件
            if 'Event_Intensity' in df.columns and 'PanicEmotion' in df.columns:
                df['Interaction_1'] = df['Event_Intensity'] * df['PanicEmotion']
            
            if 'Event_Intensity' in df.columns and 'TurnoverRate1' in df.columns:
                df['Interaction_2'] = df['Event_Intensity'] * df['TurnoverRate1']
        
        elif cluster_label == 2:
            # 簇2：宏观或结构性变革事件
            if 'Event_Intensity' in df.columns and 'AvgPE' in df.columns:
                df['Interaction_3'] = df['Event_Intensity'] * df['AvgPE']
            
            # Interaction_4 = B_E_1 * time_decay
            if global_features is not None and 'time_decay' in df.columns:
                # 为每个事件添加B_E_1值
                df['B_E_1'] = 0.0
                for event_id, group_indices in df.groupby(event_id_col).groups.items():
                    if event_id in global_features and 'B_E_1' in global_features[event_id]:
                        df.loc[group_indices, 'B_E_1'] = global_features[event_id]['B_E_1']
                
                df['Interaction_4'] = df['B_E_1'] * df['time_decay']
        
        return df
    
    @staticmethod
    def apply_kernel_pca(
        panel_data: pd.DataFrame,
        n_components: int = 3,
        min_variance_explained: float = 0.95,
        event_id_col: str = 'Event_ID',
    ) -> Tuple[pd.DataFrame, PCA, StandardScaler]:
        """
        对核函数序列进行PCA分析（排除Kernel_3）
        
        流程：
        1. 提取核函数列（Kernel_0, Kernel_1, Kernel_2, Kernel_4, Kernel_5），排除Kernel_3
        2. 按列标准化（跨越所有事件）
        3. 对整个簇进行一次PCA
        4. 分析解释方差比，决定保留主成分数量
        
        Parameters
        ----------
        panel_data : pd.DataFrame
            面板数据，必须包含核函数列
        n_components : int, default=3
            默认保留的主成分数量
        min_variance_explained : float, default=0.95
            最小累积解释方差比，如果达到此值则使用更少的主成分
        event_id_col : str, default='Event_ID'
            事件ID列名（用于验证）
        
        Returns
        -------
        Tuple[pd.DataFrame, PCA, StandardScaler]
            - 添加了主成分列的面板数据
            - PCA对象（包含载荷矩阵）
            - StandardScaler对象（用于后续解释）
        """
        df = panel_data.copy()
        
        # 提取核函数列（排除Kernel_3）
        kernel_cols = [f'Kernel_{i}' for i in [0, 1, 2, 4, 5]]
        available_kernel_cols = [col for col in kernel_cols if col in df.columns]
        
        if not available_kernel_cols:
            raise ValueError(f"面板数据中缺少核函数列: {kernel_cols}")
        
        # 提取核函数数据
        kernel_data = df[available_kernel_cols].copy()
        
        # 处理缺失值：删除包含NaN的行
        kernel_data_clean = kernel_data.dropna()
        
        if len(kernel_data_clean) == 0:
            raise ValueError("核函数数据全部为NaN，无法进行PCA分析")
        
        if len(kernel_data_clean) < n_components:
            raise ValueError(f"有效数据点数量({len(kernel_data_clean)})少于主成分数量({n_components})")
        
        # 标准化（按列）
        scaler = StandardScaler()
        kernel_data_scaled = scaler.fit_transform(kernel_data_clean)
        
        # 记录有效数据的索引
        valid_indices = kernel_data_clean.index
        
        # PCA降维
        pca = PCA(n_components=min(n_components, len(available_kernel_cols)))
        principal_components = pca.fit_transform(kernel_data_scaled)
        
        # 分析解释方差比，决定实际使用的主成分数量
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        n_components_actual = min(
            np.searchsorted(cumulative_variance, min_variance_explained) + 1,
            n_components
        )
        
        # 如果实际需要的主成分数量少于默认值，重新拟合PCA
        if n_components_actual < n_components:
            pca = PCA(n_components=n_components_actual)
            principal_components = pca.fit_transform(kernel_data_scaled)
        
        # 将主成分添加到面板数据（只对有效数据行添加，其他行设为NaN）
        for i in range(n_components_actual):
            pc_series = pd.Series(index=df.index, dtype=float)
            pc_series.loc[valid_indices] = principal_components[:, i]
            df[f'PC{i+1}'] = pc_series
        
        return df, pca, scaler


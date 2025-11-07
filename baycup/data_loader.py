"""数据加载模块"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime


class DataLoader:
    """数据加载器"""
    
    def __init__(
        self,
        stock_data_path: str = "all_stock_data_2015-2025_sorted/all_stock_data_2015-2025_sorted.csv",
        factor_data_path: str = "指标模型和无风险利率/三因子模型指标/三因子模型指标(日)沪深A股/STK_MKT_THRFACDAY.csv",
        risk_free_rate_path: str = "指标模型和无风险利率/无风险利率文件/TRD_Nrrate.csv",
        market_structure_path: str = "日市场规模统计223317136(仅供南京财经大学使用)/TRD_MKStructD.csv",
        interbank_lending_path: str = "银行间同业拆借数据日度数据224153156(仅供南京财经大学使用)/CMMPI_Uimd.csv",
    ):
        """
        初始化数据加载器
        
        Parameters
        ----------
        stock_data_path : str
            股票交易数据文件路径（单个CSV文件）
        factor_data_path : str
            三因子模型数据文件路径
        risk_free_rate_path : str
            无风险利率数据文件路径
        market_structure_path : str
            日市场规模统计数据文件路径
        interbank_lending_path : str
            银行间同业拆借数据文件路径
        """
        self.stock_data_path = Path(stock_data_path)
        self.factor_data_path = Path(factor_data_path)
        self.risk_free_rate_path = Path(risk_free_rate_path)
        self.market_structure_path = Path(market_structure_path)
        self.interbank_lending_path = Path(interbank_lending_path)
    
    def load_stock_data(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """
        加载股票交易数据
        
        使用分块读取优化大文件性能
        
        Parameters
        ----------
        stock_codes : List[str]
            股票代码列表（格式：000001.SZ, 600000.SH等）
        start_date : str
            开始日期 (YYYY-MM-DD)
        end_date : str
            结束日期 (YYYY-MM-DD)
        
        Returns
        -------
        pd.DataFrame
            包含 time, code, close 等字段的DataFrame
        """
        if not self.stock_data_path.exists():
            raise FileNotFoundError(f"股票交易数据文件不存在: {self.stock_data_path}")
        
        # 转换日期范围
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        start_date_str = start_dt.strftime('%Y%m%d')
        end_date_str = end_dt.strftime('%Y%m%d')
        
        # 使用分块读取优化性能
        chunks = []
        chunk_size = 100000  # 每次读取10万行
        
        print(f"  正在加载股票数据: {len(stock_codes)} 只股票, 日期范围 [{start_date}, {end_date}]...")
        
        for chunk in pd.read_csv(
            self.stock_data_path,
            encoding='utf-8',
            chunksize=chunk_size,
            dtype={'trade_date': str},  # 保持trade_date为字符串以便快速筛选
        ):
            # 先按日期范围筛选（字符串比较更快）
            chunk_filtered = chunk[
                (chunk['trade_date'] >= start_date_str) & 
                (chunk['trade_date'] <= end_date_str)
            ].copy()
            
            if chunk_filtered.empty:
                continue
            
            # 筛选股票代码
            if stock_codes:
                chunk_filtered = chunk_filtered[chunk_filtered['ts_code'].isin(stock_codes)].copy()
            
            if not chunk_filtered.empty:
                chunks.append(chunk_filtered)
        
        if not chunks:
            raise ValueError(f"未找到股票代码 {stock_codes} 在日期范围 [{start_date}, {end_date}] 内的数据")
        
        # 合并所有块
        df = pd.concat(chunks, ignore_index=True)
        
        # 转换日期格式：从YYYYMMDD字符串转为datetime
        df['time'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
        
        # 重命名列：ts_code -> code
        df = df.rename(columns={'ts_code': 'code'})
        
        # 再次按日期范围筛选（确保精度）
        mask = (df['time'] >= start_dt) & (df['time'] <= end_dt)
        df = df[mask].copy()
        
        # 再次筛选股票代码（确保准确性）
        if stock_codes:
            df = df[df['code'].isin(stock_codes)].copy()
        
        if df.empty:
            raise ValueError(f"未找到股票代码 {stock_codes} 在日期范围 [{start_date}, {end_date}] 内的数据")
        
        # 排序
        result = df.sort_values(['code', 'time']).reset_index(drop=True)
        
        print(f"  已加载 {len(result)} 行数据")
        
        return result
    
    def load_factor_data(
        self,
        market_type_id: str = "P9706",
        start_date: str = None,
        end_date: str = None,
        factor_type: str = "circulating",
    ) -> pd.DataFrame:
        """
        加载三因子模型数据
        
        Parameters
        ----------
        market_type_id : str
            市场类型ID，默认为P9706（沪深A股）
        start_date : str, optional
            开始日期 (YYYY-MM-DD)
        end_date : str, optional
            结束日期 (YYYY-MM-DD)
        factor_type : str
            因子类型: "circulating" 或 "total"
        
        Returns
        -------
        pd.DataFrame
            包含 TradingDate 和因子列的DataFrame
        """
        if not self.factor_data_path.exists():
            raise FileNotFoundError(f"三因子数据文件不存在: {self.factor_data_path}")
        
        df = pd.read_csv(self.factor_data_path, encoding='utf-8')
        
        # 筛选市场类型
        df = df[df['MarkettypeID'] == market_type_id].copy()
        
        if df.empty:
            raise ValueError(f"未找到市场类型 {market_type_id} 的数据")
        
        # 转换日期
        df['TradingDate'] = pd.to_datetime(df['TradingDate'])
        
        # 筛选日期范围
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['TradingDate'] >= start_dt].copy()
        
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['TradingDate'] <= end_dt].copy()
        
        # 选择因子列
        if factor_type == "circulating":
            factor_cols = ['TradingDate', 'RiskPremium1', 'SMB1', 'HML1']
            df = df[factor_cols].copy()
            df = df.rename(columns={
                'RiskPremium1': 'RiskPremium',
                'SMB1': 'SMB',
                'HML1': 'HML',
            })
        elif factor_type == "total":
            factor_cols = ['TradingDate', 'RiskPremium2', 'SMB2', 'HML2']
            df = df[factor_cols].copy()
            df = df.rename(columns={
                'RiskPremium2': 'RiskPremium',
                'SMB2': 'SMB',
                'HML2': 'HML',
            })
        else:
            raise ValueError(f"不支持的因子类型: {factor_type}，应为 'circulating' 或 'total'")
        
        df = df.sort_values('TradingDate')
        df = df.reset_index(drop=True)
        
        return df
    
    def load_risk_free_rate(
        self,
        start_date: str = None,
        end_date: str = None,
    ) -> pd.DataFrame:
        """
        加载无风险利率数据
        
        Parameters
        ----------
        start_date : str, optional
            开始日期 (YYYY-MM-DD)
        end_date : str, optional
            结束日期 (YYYY-MM-DD)
        
        Returns
        -------
        pd.DataFrame
            包含 Clsdt 和 Nrrdaydt 列的DataFrame
        """
        if not self.risk_free_rate_path.exists():
            raise FileNotFoundError(f"无风险利率文件不存在: {self.risk_free_rate_path}")
        
        df = pd.read_csv(self.risk_free_rate_path, encoding='utf-8')
        
        # 转换日期
        df['Clsdt'] = pd.to_datetime(df['Clsdt'])
        
        # 筛选日期范围
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['Clsdt'] >= start_dt].copy()
        
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['Clsdt'] <= end_dt].copy()
        
        # 只保留日期和日度化无风险利率
        df = df[['Clsdt', 'Nrrdaydt']].copy()
        df = df.rename(columns={'Clsdt': 'TradingDate', 'Nrrdaydt': 'RiskFreeRate'})
        
        # 将百分比转换为小数
        df['RiskFreeRate'] = df['RiskFreeRate'] / 100.0
        
        df = df.sort_values('TradingDate')
        df = df.reset_index(drop=True)
        
        return df
    
    def load_market_structure_data(
        self,
        data_sgn_code: str = "11",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        加载日市场规模统计数据
        
        Parameters
        ----------
        data_sgn_code : str
            统计口径编码，默认为"11"（沪深股票）
            上交所：1:沪股票;2:沪主板A;3:沪主板B;4:科创板
            深交所：5:深股票;6:深主板A;7:深主板B;8:创业板
            北交所：9:北交所股票
            11:沪深股票;12:沪深主板A股;13:沪深主板B股;14:沪深京股票
        start_date : str, optional
            开始日期 (YYYY-MM-DD)
        end_date : str, optional
            结束日期 (YYYY-MM-DD)
        
        Returns
        -------
        pd.DataFrame
            包含 TradingDate, AvgPE, TurnoverRate1 的DataFrame
        """
        if not self.market_structure_path.exists():
            raise FileNotFoundError(f"日市场规模统计数据文件不存在: {self.market_structure_path}")
        
        df = pd.read_csv(self.market_structure_path, encoding='utf-8')
        
        # 将DataSgnCode转换为字符串以便比较
        df['DataSgnCode'] = df['DataSgnCode'].astype(str)
        data_sgn_code_str = str(data_sgn_code)
        
        # 检查可用的编码
        available_codes = df['DataSgnCode'].unique().tolist()
        
        # 筛选统计口径编码
        df_filtered = df[df['DataSgnCode'] == data_sgn_code_str].copy()
        
        if df_filtered.empty:
            # 如果指定的编码不存在，尝试使用第一个可用的编码
            if available_codes:
                fallback_code = str(available_codes[0])
                print(f"警告: 未找到统计口径编码 {data_sgn_code} 的数据")
                print(f"      使用可用的编码 {fallback_code} 替代")
                df_filtered = df[df['DataSgnCode'] == fallback_code].copy()
            else:
                raise ValueError(
                    f"未找到统计口径编码 {data_sgn_code} 的数据，"
                    f"且数据文件中没有可用的编码"
                )
        
        df = df_filtered
        
        # 转换日期
        df['SgnDate'] = pd.to_datetime(df['SgnDate'])
        
        # 筛选日期范围
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['SgnDate'] >= start_dt].copy()
        
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['SgnDate'] <= end_dt].copy()
        
        # 重命名日期列为TradingDate以便统一
        df = df.rename(columns={'SgnDate': 'TradingDate'})
        
        # 确保数值列为float类型
        df['AvgPE'] = pd.to_numeric(df['AvgPE'], errors='coerce')
        df['TurnoverRate1'] = pd.to_numeric(df['TurnoverRate1'], errors='coerce')
        
        df = df.sort_values('TradingDate')
        df = df.reset_index(drop=True)
        
        return df
    
    def load_interbank_lending_data(
        self,
        maturity: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_panic_emotion: bool = True,
    ) -> pd.DataFrame:
        """
        加载银行间同业拆借数据
        
        Parameters
        ----------
        maturity : str
            期限类别，默认为"1d"（1天）
            可选值：1d, 7d, 14d, 20d, 21d, 30d, 60d, 90d, 120d, 1m, 2m, 3m, 4m, 6m, 9m, 1y
        start_date : str, optional
            开始日期 (YYYY-MM-DD)
        end_date : str, optional
            结束日期 (YYYY-MM-DD)
        include_panic_emotion : bool, default=True
            是否计算恐慌情绪指标（日度拆借利率 - 无风险利率）
        
        Returns
        -------
        pd.DataFrame
            包含 TradingDate, DailyRate 的DataFrame
            如果 include_panic_emotion=True，还包含 PanicEmotion 列
        """
        if not self.interbank_lending_path.exists():
            raise FileNotFoundError(f"银行间同业拆借数据文件不存在: {self.interbank_lending_path}")
        
        df = pd.read_csv(self.interbank_lending_path, encoding='utf-8')
        
        # 筛选期限类别
        df = df[df['Uimd01'] == maturity].copy()
        
        if df.empty:
            raise ValueError(f"未找到期限类别 {maturity} 的数据")
        
        # 转换日期
        df['Datesgn'] = pd.to_datetime(df['Datesgn'])
        
        # 筛选日期范围
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['Datesgn'] >= start_dt].copy()
        
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['Datesgn'] <= end_dt].copy()
        
        # 重命名日期列
        df = df.rename(columns={'Datesgn': 'TradingDate'})
        
        # 确保利率为数值类型
        df['Uimd07'] = pd.to_numeric(df['Uimd07'], errors='coerce')
        
        # 连续复利转换：将年化利率转换为日度利率
        # r_daily = (1 + r_annual/100)^(1/365) - 1
        df['DailyRate'] = (1 + df['Uimd07'] / 100.0) ** (1.0 / 365.0) - 1.0
        
        # 如果要求计算恐慌情绪指标
        if include_panic_emotion:
            # 加载无风险利率
            rf_data = self.load_risk_free_rate(
                start_date=start_date,
                end_date=end_date,
            )
            
            # 合并数据
            df = pd.merge(
                df,
                rf_data[['TradingDate', 'RiskFreeRate']],
                on='TradingDate',
                how='left'
            )
            
            # 计算恐慌情绪指标：日度拆借利率 - 无风险利率
            df['PanicEmotion'] = df['DailyRate'] - df['RiskFreeRate']
            
            # 删除临时列
            df = df.drop(columns=['RiskFreeRate'])
        
        # 只保留需要的列
        result_cols = ['TradingDate', 'DailyRate']
        if include_panic_emotion:
            result_cols.append('PanicEmotion')
        
        df = df[result_cols].copy()
        
        df = df.sort_values('TradingDate')
        df = df.reset_index(drop=True)
        
        return df
    
    def get_market_environment(
        self,
        target_date: str,
        market_structure_code: str = "5",
        interbank_maturity: str = "1d",
    ) -> Dict[str, float]:
        """
        获取指定日期的市场环境数据
        
        用于早期特征提取（F11, F12, F13）
        
        Parameters
        ----------
        target_date : str
            目标日期 (YYYY-MM-DD)
        market_structure_code : str, default="5"
            日市场规模统计口径编码
        interbank_maturity : str, default="1d"
            银行间拆借期限类别
        
        Returns
        -------
        Dict[str, float]
            市场环境数据字典，包含：
            - VIX: 市场恐慌情绪（银行间拆借利率 - 无风险利率）
            - TurnoverRate: 市场整体换手率
            - AvgPE: 市场平均市盈率
        
        Raises
        ------
        ValueError
            如果指定日期没有数据
        """
        # 尝试获取目标日期的数据，如果失败则尝试前几个交易日
        target_dt = pd.to_datetime(target_date)
        max_lookback_days = 5  # 最多向前查找5个交易日
        
        market_structure = None
        interbank_data = None
        
        for i in range(max_lookback_days):
            try_date = (target_dt - pd.Timedelta(days=i)).strftime('%Y-%m-%d')
            
            # 加载市场结构数据
            market_structure = self.load_market_structure_data(
                data_sgn_code=market_structure_code,
                start_date=try_date,
                end_date=try_date,
            )
            
            # 加载银行间拆借数据（包含恐慌情绪）
            interbank_data = self.load_interbank_lending_data(
                maturity=interbank_maturity,
                start_date=try_date,
                end_date=try_date,
                include_panic_emotion=True,
            )
            
            if not market_structure.empty and not interbank_data.empty:
                break
        
        # 合并数据
        if market_structure is None or market_structure.empty:
            raise ValueError(f"未找到日期 {target_date} 附近（前{max_lookback_days}个交易日）的市场结构数据")
        
        if interbank_data is None or interbank_data.empty:
            raise ValueError(f"未找到日期 {target_date} 附近（前{max_lookback_days}个交易日）的银行间拆借数据")
        
        # 合并
        merged = pd.merge(
            market_structure[['TradingDate', 'AvgPE', 'TurnoverRate1']],
            interbank_data[['TradingDate', 'PanicEmotion']],
            on='TradingDate',
            how='inner'
        )
        
        if merged.empty:
            raise ValueError(f"未找到日期 {target_date} 的完整市场环境数据")
        
        # 返回第一行数据
        row = merged.iloc[0]
        return {
            'VIX': float(row['PanicEmotion']),
            'TurnoverRate': float(row['TurnoverRate1']),
            'AvgPE': float(row['AvgPE']),
        }
    
    def get_stock_static_features(
        self,
        stock_codes: List[str],
        reference_date: str,
    ) -> Dict[str, float]:
        """
        获取股票静态特征（用于早期特征提取F17, F18）
        
        注意：由于股票数据文件中没有市值和市盈率字段，
        此方法返回基于市场平均值的估计值。
        如果需要精确的股票市值和市盈率，需要额外的数据源。
        
        Parameters
        ----------
        stock_codes : List[str]
            股票代码列表
        reference_date : str
            参考日期 (YYYY-MM-DD)，用于获取市场平均值
        
        Returns
        -------
        Dict[str, float]
            股票静态特征字典，包含：
            - AvgMarketCap: 平均市值（使用市场平均值估计）
            - AvgPE: 平均市盈率（使用市场平均值）
        
        Note
        ----
        由于数据限制，此方法返回市场平均值作为估计。
        实际应用中应使用包含股票市值和市盈率的完整数据源。
        """
        # 获取市场平均市盈率
        market_env = self.get_market_environment(reference_date)
        avg_pe = market_env['AvgPE']
        
        # 由于没有市值数据，使用市场平均值作为估计
        # 实际应用中应使用包含股票市值的数据源
        return {
            'AvgMarketCap': float('nan'),  # 需要额外数据源
            'AvgPE': avg_pe,  # 使用市场平均值
        }
    


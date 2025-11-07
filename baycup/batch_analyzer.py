"""批量事件分析模块"""

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import zipfile
import shutil

from .event_analyzer import EventAnalyzer
from .data_loader import DataLoader
from .visualizer import EventVisualizer


class BatchEventAnalyzer:
    """批量事件分析器"""
    
    def __init__(
        self,
        stock_data_path: str = "all_stock_data_2015-2025_sorted/all_stock_data_2015-2025_sorted.csv",
        factor_data_path: str = "指标模型和无风险利率/三因子模型指标/三因子模型指标(日)沪深A股/STK_MKT_THRFACDAY.csv",
        risk_free_rate_path: str = "指标模型和无风险利率/无风险利率文件/TRD_Nrrate.csv",
    ):
        """
        初始化批量分析器
        
        Parameters
        ----------
        stock_data_path : str
            股票交易数据文件路径（单个CSV文件）
        factor_data_path : str
            三因子模型数据文件路径
        risk_free_rate_path : str
            无风险利率数据文件路径
        """
        self.data_loader = DataLoader(
            stock_data_path=stock_data_path,
            factor_data_path=factor_data_path,
            risk_free_rate_path=risk_free_rate_path,
        )
        self.analyzer = EventAnalyzer(
            stock_data_path=stock_data_path,
            factor_data_path=factor_data_path,
            risk_free_rate_path=risk_free_rate_path,
        )
        self._max_date = None
    
    def get_max_available_date(self) -> pd.Timestamp:
        """
        获取数据集中最晚的可用日期
        
        Returns
        -------
        pd.Timestamp
            最晚的可用日期
        """
        if self._max_date is not None:
            return self._max_date
        
        # 尝试加载因子数据来获取最晚日期（通常因子数据覆盖完整）
        try:
            factor_data = self.data_loader.load_factor_data()
            max_date = factor_data['TradingDate'].max()
            self._max_date = pd.to_datetime(max_date)
            return self._max_date
        except Exception as e:
            print(f"警告: 无法从因子数据获取最晚日期: {e}")
            # 备用方案：从股票数据获取
            try:
                # 读取股票数据文件获取最晚日期
                df = pd.read_csv(self.data_loader.stock_data_path, encoding='utf-8')
                df['time'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                max_date = df['time'].max()
                self._max_date = pd.to_datetime(max_date)
                return self._max_date
            except Exception as e2:
                print(f"警告: 无法从股票数据获取最晚日期: {e2}")
                # 默认使用一个较晚的日期
                self._max_date = pd.to_datetime("2025-10-30")
                return self._max_date
    
    @staticmethod
    def _backup_and_clear_output(output_path: Path):
        """
        备份并清空输出目录
        
        Parameters
        ----------
        output_path : Path
            输出目录路径
        """
        if not output_path.exists():
            return
        
        # 检查目录是否有内容
        existing_files = list(output_path.iterdir())
        if not existing_files:
            print("输出目录为空，无需备份")
            return
        
        # 生成备份文件名（带时间戳）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"backup_{timestamp}.zip"
        backup_path = output_path.parent / backup_filename
        
        print(f"正在备份输出目录到: {backup_path}")
        
        # 创建压缩包备份
        try:
            with zipfile.ZipFile(backup_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in existing_files:
                    # 跳过已存在的备份文件
                    if file_path.name.endswith('.zip') and file_path.name.startswith('backup_'):
                        continue
                    if file_path.is_file():
                        # 使用相对路径作为zip内的路径
                        zipf.write(file_path, arcname=file_path.name)
                    elif file_path.is_dir():
                        # 递归添加目录
                        for dir_file in file_path.rglob('*'):
                            if dir_file.is_file():
                                # 保持目录结构
                                arcname = dir_file.relative_to(output_path)
                                zipf.write(dir_file, arcname=arcname)
            
            print(f"备份完成: {backup_path}")
            
            # 清空输出目录（但保留备份文件）
            print("正在清空输出目录...")
            for item in existing_files:
                if item.name != backup_filename:  # 不删除刚创建的备份
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
            
            print("输出目录已清空")
            
        except Exception as e:
            print(f"警告: 备份或清空输出目录失败: {e}")
            print("将继续使用现有输出目录")
    
    def analyze_events_from_json(
        self,
        json_path: str,
        output_dir: str = "output/events",
        estimation_window: int = 252,
        initial_window_length: int = 30,
        stability_test_window: int = 30,
        factor_type: str = "circulating",
        sigma_min: float = 0.005,
        sigma_min_cross: float = 0.001,
        B_min: int = 5,
        min_breadth_filter: int = 10,
    ) -> pd.DataFrame:
        """
        从JSON文件批量分析事件
        
        Parameters
        ----------
        json_path : str
            JSON文件路径
        output_dir : str
            输出目录
        estimation_window : int
            三因子模型估计窗口长度（交易日）
        initial_window_length : int
            初始预测终点相对起点的长度L（交易日）
        stability_test_window : int
            平稳性检验滑动窗口长度（交易日）
        factor_type : str
            三因子类型："circulating" 或 "total"
        sigma_min : float, default=0.005
            最小噪音水平，用于核函数1的稳健性处理
        sigma_min_cross : float, default=0.001
            截面最小标准差，用于核函数3的稳健性处理
        B_min : int, default=5
            有效信号窗口最小样本数
        min_breadth_filter : int, default=10
            事件过滤的最小广度阈值，B_E(1) < min_breadth_filter 的事件将被过滤
        
        Returns
        -------
        pd.DataFrame
            包含所有事件分析结果的汇总DataFrame
        """
        # 读取JSON文件
        with open(json_path, 'r', encoding='utf-8') as f:
            events = json.load(f)
        
        # 获取数据集最晚日期
        max_available_date = self.get_max_available_date()
        print(f"数据集最晚日期: {max_available_date.date()}")
        
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 备份并清空输出目录
        self._backup_and_clear_output(output_path)
        
        # 存储所有事件的结果
        all_results = []
        summary_results = []
        
        # 逐个分析事件
        for event_idx, event in enumerate(events, 1):
            event_start_date = event[0]
            event_estimated_end_date = event[1]
            stock_codes_raw = event[2]
            event_description = event[3] if len(event) > 3 else ""
            
            print(f"\n{'='*60}")
            print(f"事件 {event_idx}/{len(events)}")
            print(f"开始日期: {event_start_date}")
            print(f"预计结束日期: {event_estimated_end_date}")
            print(f"股票数量: {len(stock_codes_raw)}")
            print(f"事件描述: {event_description[:100]}...")
            print(f"{'='*60}")
            
            # 股票代码已经是.SZ/.SH格式，直接使用
            stock_codes = stock_codes_raw
            
            # 处理结束日期：如果超过数据集最晚日期，使用最晚日期
            event_estimated_end_dt = pd.to_datetime(event_estimated_end_date)
            if event_estimated_end_dt > max_available_date:
                actual_end_date = max_available_date.strftime("%Y-%m-%d")
                print(f"警告: 预计结束日期 {event_estimated_end_date} 超过数据集最晚日期，使用 {actual_end_date}")
            else:
                actual_end_date = event_estimated_end_date
            
            # 执行分析
            try:
                result = self.analyzer.calculate_event_intensity_breadth(
                    stock_codes=stock_codes,
                    event_start_date=event_start_date,
                    event_estimated_end_date=actual_end_date,
                    estimation_window=estimation_window,
                    initial_window_length=initial_window_length,
                    stability_test_window=stability_test_window,
                    factor_type=factor_type,
                    sigma_min=sigma_min,
                    sigma_min_cross=sigma_min_cross,
                    B_min=B_min,
                )
                
                # 事件过滤：检查 B_E(1) < min_breadth_filter
                if not result.empty:
                    B_E_1 = result.iloc[0]['breadth'] if 'breadth' in result.columns else 0
                    if B_E_1 < min_breadth_filter:
                        print(f"警告: 事件 {event_idx} 的初始广度 B_E(1) = {B_E_1} < {min_breadth_filter}，已过滤")
                        summary_results.append({
                            'event_id': event_idx,
                            'event_start_date': event_start_date,
                            'event_estimated_end_date': actual_end_date,
                            'stock_count': len(stock_codes),
                            'total_trading_days': len(result),
                            'avg_intensity': None,
                            'max_intensity': None,
                            'avg_breadth': None,
                            # 注意：对于被过滤的事件，max_breadth字段实际存储的是初始广度B_E(1)，
                            # 而不是最大广度。这是为了保持与历史数据的兼容性。
                            'max_breadth': B_E_1,
                            'event_description': event_description,
                            'filtered': True,
                            'filter_reason': f'B_E(1)={B_E_1} < {min_breadth_filter}',
                        })
                        continue
                else:
                    print(f"警告: 事件 {event_idx} 无有效结果，已过滤")
                    summary_results.append({
                        'event_id': event_idx,
                        'event_start_date': event_start_date,
                        'event_estimated_end_date': actual_end_date,
                        'stock_count': len(stock_codes),
                        'total_trading_days': 0,
                        'avg_intensity': None,
                        'max_intensity': None,
                        'avg_breadth': None,
                        'max_breadth': None,
                        'event_description': event_description,
                        'filtered': True,
                        'filter_reason': '无有效结果',
                    })
                    continue
                
                # 添加事件信息
                result['event_id'] = event_idx
                result['event_start_date'] = event_start_date
                result['event_estimated_end_date'] = actual_end_date
                result['stock_count'] = len(stock_codes)
                result['event_description'] = event_description
                
                # 保存单个事件的结果
                event_output_file = output_path / f"event_{event_idx:02d}_{event_start_date.replace('-', '')}.csv"
                result.to_csv(event_output_file, index=False, encoding='utf-8-sig')
                print(f"结果已保存至: {event_output_file}")
                
                # 生成图表
                if not result.empty:
                    try:
                        visualizer = EventVisualizer()
                        event_info = {
                            'event_start_date': event_start_date,
                            'event_estimated_end_date': actual_end_date,
                            'stock_count': len(stock_codes),
                            'total_trading_days': len(result),
                            'event_description': event_description,
                        }
                        
                        # 生成分离的图表（强度、广度、kernel_0）
                        plot_path_separated = event_output_file.parent / (event_output_file.stem + '_plot_separated.png')
                        visualizer.plot_intensity_breadth(result, str(plot_path_separated), event_info)
                        
                        # 生成组合图表（强度+广度+kernel_0在同一图表）
                        plot_path_combined = event_output_file.parent / (event_output_file.stem + '_plot.png')
                        visualizer.plot_combined(result, str(plot_path_combined), event_info)
                        
                        # 生成所有核函数图表（6个核函数）
                        plot_path_kernels = event_output_file.parent / (event_output_file.stem + '_plot_kernels.png')
                        visualizer.plot_all_kernels(result, str(plot_path_kernels), event_info)
                        
                        print(f"图表已保存: {plot_path_separated}, {plot_path_combined}, {plot_path_kernels}")
                    except Exception as plot_error:
                        print(f"Warning: Chart generation failed for event {event_idx}: {plot_error}")
                
                # 添加到汇总列表
                all_results.append(result)
                
                # 计算摘要统计
                if not result.empty:
                    summary_data = {
                        'event_id': event_idx,
                        'event_start_date': event_start_date,
                        'event_estimated_end_date': actual_end_date,
                        'stock_count': len(stock_codes),
                            'total_trading_days': len(result),
                            'avg_intensity': result['intensity'].mean(),
                            'max_intensity': result['intensity'].max(),
                            'avg_breadth': result['breadth'].mean(),
                            'max_breadth': result['breadth'].max(),
                            'event_description': event_description,
                            'filtered': False,
                        }
                        # 如果有kernel_0数据，添加到摘要中（对应原来的total_impact）
                    if 'kernel_0' in result.columns:
                        summary_data['avg_kernel_0'] = result['kernel_0'].mean()
                        summary_data['max_kernel_0'] = result['kernel_0'].max()
                        print(f"分析摘要: {len(result)}个交易日, 平均强度={result['intensity'].mean():.6f}, 最大广度={result['breadth'].max()}, 最大kernel_0={result['kernel_0'].max():.6f}")
                    else:
                        print(f"分析摘要: {len(result)}个交易日, 平均强度={result['intensity'].mean():.6f}, 最大广度={result['breadth'].max()}")
                    summary_results.append(summary_data)
                else:
                    print(f"警告: 事件 {event_idx} 无有效结果")
                    summary_results.append({
                        'event_id': event_idx,
                        'event_start_date': event_start_date,
                        'event_estimated_end_date': actual_end_date,
                        'stock_count': len(stock_codes),
                        'total_trading_days': 0,
                        'avg_intensity': None,
                        'max_intensity': None,
                        'avg_breadth': None,
                        'max_breadth': None,
                        'avg_kernel_0': None,
                        'max_kernel_0': None,
                        'event_description': event_description,
                        'filtered': False,
                    })
                
            except Exception as e:
                print(f"错误: 事件 {event_idx} 分析失败: {e}")
                import traceback
                traceback.print_exc()
                summary_results.append({
                    'event_id': event_idx,
                    'event_start_date': event_start_date,
                    'event_estimated_end_date': actual_end_date,
                    'stock_count': len(stock_codes),
                    'total_trading_days': None,
                    'avg_intensity': None,
                    'max_intensity': None,
                    'avg_breadth': None,
                    'max_breadth': None,
                    'avg_kernel_0': None,
                    'max_kernel_0': None,
                    'event_description': event_description,
                    'filtered': False,
                    'error': str(e),
                })
                continue
        
        # 合并所有结果
        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            combined_output_file = output_path / "all_events_combined.csv"
            combined_results.to_csv(combined_output_file, index=False, encoding='utf-8-sig')
            print(f"\n所有事件合并结果已保存至: {combined_output_file}")
        else:
            combined_results = pd.DataFrame()
            print("\n警告: 没有成功分析的事件")
        
        # 保存摘要
        if summary_results:
            summary_df = pd.DataFrame(summary_results)
            summary_output_file = output_path / "events_summary.csv"
            summary_df.to_csv(summary_output_file, index=False, encoding='utf-8-sig')
            print(f"事件摘要已保存至: {summary_output_file}")
        
        return combined_results


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="批量事件强度与广度分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--events-json",
        type=str,
        default="events.json",
        help="事件JSON文件路径，默认 events.json",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/events",
        help="输出目录，默认 output/events",
    )
    
    parser.add_argument(
        "--estimation-window",
        type=int,
        default=252,
        help="三因子模型估计窗口长度（交易日），默认252",
    )
    
    parser.add_argument(
        "--initial-window-length",
        type=int,
        default=30,
        help="初始预测终点相对起点的长度L（交易日），默认30",
    )
    
    parser.add_argument(
        "--stability-test-window",
        type=int,
        default=30,
        help="平稳性检验滑动窗口长度（交易日），默认30",
    )
    
    parser.add_argument(
        "--factor-type",
        type=str,
        default="circulating",
        choices=["circulating", "total"],
        help="三因子类型：circulating（流通市值加权）或 total（总市值加权），默认circulating",
    )
    
    parser.add_argument(
        "--sigma-min",
        type=float,
        default=0.005,
        help="最小噪音水平，用于核函数1的稳健性处理，默认0.005",
    )
    
    parser.add_argument(
        "--sigma-min-cross",
        type=float,
        default=0.001,
        help="截面最小标准差，用于核函数3的稳健性处理，默认0.001",
    )
    
    parser.add_argument(
        "--B-min",
        type=int,
        default=5,
        help="有效信号窗口最小样本数，默认5",
    )
    
    parser.add_argument(
        "--min-breadth-filter",
        type=int,
        default=10,
        help="事件过滤的最小广度阈值，B_E(1) < 该值的事件将被过滤，默认10",
    )
    
    args = parser.parse_args()
    
    # 创建批量分析器
    batch_analyzer = BatchEventAnalyzer()
    
    # 执行批量分析
    try:
        result = batch_analyzer.analyze_events_from_json(
            json_path=args.events_json,
            output_dir=args.output_dir,
            estimation_window=args.estimation_window,
            initial_window_length=args.initial_window_length,
            stability_test_window=args.stability_test_window,
            factor_type=args.factor_type,
            sigma_min=args.sigma_min,
            sigma_min_cross=args.sigma_min_cross,
            B_min=args.B_min,
            min_breadth_filter=args.min_breadth_filter,
        )
        
        print(f"\n批量分析完成！共处理 {len(result['event_id'].unique()) if not result.empty else 0} 个事件")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


"""事件强度与广度分析主模块"""

import pandas as pd
import argparse
import json
from pathlib import Path
from typing import List

from .event_analyzer import EventAnalyzer
from .visualizer import EventVisualizer


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="事件强度与广度分析系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--stock-codes",
        type=str,
        required=True,
        help="股票代码列表，逗号分隔（如：600000.SH,000001.SZ）",
    )
    
    parser.add_argument(
        "--start-date",
        type=str,
        required=True,
        help="事件开始日期（YYYY-MM-DD）",
    )
    
    parser.add_argument(
        "--end-date",
        type=str,
        required=True,
        help="事件预估结束日期（YYYY-MM-DD）",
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
        "--output",
        type=str,
        default="output/event_analysis.csv",
        help="输出文件路径，默认 output/event_analysis.csv",
    )
    
    parser.add_argument(
        "--output-format",
        type=str,
        default="csv",
        choices=["csv", "json"],
        help="输出格式：csv 或 json，默认csv",
    )
    
    args = parser.parse_args()
    
    # 解析股票代码
    stock_codes = [code.strip() for code in args.stock_codes.split(",")]
    
    # 创建分析器
    analyzer = EventAnalyzer()
    
    # 执行分析
    print(f"开始分析事件强度与广度...")
    print(f"股票代码: {stock_codes}")
    print(f"事件开始日期: {args.start_date}")
    print(f"事件预估结束日期: {args.end_date}")
    
    try:
        result = analyzer.calculate_event_intensity_breadth(
            stock_codes=stock_codes,
            event_start_date=args.start_date,
            event_estimated_end_date=args.end_date,
            estimation_window=args.estimation_window,
            initial_window_length=args.initial_window_length,
            stability_test_window=args.stability_test_window,
            factor_type=args.factor_type,
        )
        
        # 确保输出目录存在
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存结果
        if args.output_format == "csv":
            result.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"结果已保存至: {output_path}")
        else:  # json
            # 转换为JSON格式
            json_data = {
                "event_info": {
                    "start_date": args.start_date,
                    "end_date": args.end_date,
                    "stock_codes": stock_codes,
                    "total_stocks": len(stock_codes),
                },
                "time_series": result.to_dict("records"),
            }
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2, default=str)
            print(f"结果已保存至: {output_path}")
        
        # 显示摘要统计
        print("\n分析摘要:")
        print(f"  总交易日数: {len(result)}")
        print(f"  平均强度: {result['intensity'].mean():.6f}")
        print(f"  最大强度: {result['intensity'].max():.6f}")
        print(f"  平均广度: {result['breadth'].mean():.1f}")
        print(f"  最大广度: {result['breadth'].max()}")
        if 'kernel_0' in result.columns:
            print(f"  平均kernel_0: {result['kernel_0'].mean():.6f}")
            print(f"  最大kernel_0: {result['kernel_0'].max():.6f}")
        
        # 生成图表
        if not result.empty:
            # 构建事件信息
            event_info = {
                'event_start_date': args.start_date,
                'event_estimated_end_date': args.end_date,
                'stock_count': len(stock_codes),
                'total_trading_days': len(result),
            }
            
            # 生成图表路径
            if args.output_format == "csv":
                plot_path = str(output_path).replace('.csv', '_plot.png')
            else:
                plot_path = str(output_path).replace('.json', '_plot.png')
            
            print("\nGenerating charts...")
            try:
                visualizer = EventVisualizer()
                # 生成分离的图表
                plot_path_separated = plot_path.replace('_plot.png', '_plot_separated.png')
                visualizer.plot_intensity_breadth(result, plot_path_separated, event_info)
                # 生成组合图表
                visualizer.plot_combined(result, plot_path, event_info)
            except Exception as plot_error:
                print(f"Warning: Chart generation failed: {plot_error}")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


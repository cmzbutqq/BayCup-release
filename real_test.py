#!/usr/bin/env python3
"""实测功能主程序入口"""

import argparse
import sys
from pathlib import Path
import numpy as np

from baycup.real_test_analyzer import RealTestAnalyzer
from baycup.real_test_report_generator import RealTestReportGenerator


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='实测功能：分析未来事件并生成报告',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 最简使用方式（使用所有默认参数）
  uv run python real_test.py
  
  # 指定输出目录
  uv run python real_test.py --output-dir output/real_test
  
  # 指定事件文件
  uv run python real_test.py --events-json test_events.json
  
  # 自定义数据路径（通常不需要）
  uv run python real_test.py \\
    --stock-data-path "all_stock_data_2014-2025_sorted/all_stock_data_2014-2025_sorted.csv" \\
    --factor-data-path "三因子模型指标(日)000135252(仅供上海大学使用)/STK_MKT_THRFACDAY.csv" \\
    --risk-free-rate-path "无风险利率文件200917093(仅供上海大学使用)/TRD_Nrrate.csv"
  
  # 强制指定聚类（0/1/2）
  uv run python real_test.py --force-cluster 0
        """
    )
    
    parser.add_argument(
        '--events-json',
        type=str,
        default='test_events.json',
        help='事件JSON文件路径（默认: test_events.json）'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/real_test',
        help='输出目录（默认: output/real_test）'
    )
    
    parser.add_argument(
        '--stock-data-path',
        type=str,
        default=None,
        help='股票数据路径（可选，默认使用实测数据）'
    )
    
    parser.add_argument(
        '--factor-data-path',
        type=str,
        default=None,
        help='三因子数据路径（可选，默认使用实测数据）'
    )
    
    parser.add_argument(
        '--risk-free-rate-path',
        type=str,
        default=None,
        help='无风险利率路径（可选，默认使用实测数据）'
    )
    
    parser.add_argument(
        '--models-dir',
        type=str,
        default='output/third_round/models',
        help='模型文件目录（默认: output/third_round/models）'
    )
    
    parser.add_argument(
        '--garch-params-path',
        type=str,
        default='documents/GARCH参数.json',
        help='GARCH参数JSON文件路径（默认: documents/GARCH参数.json）'
    )
    
    parser.add_argument(
        '--force-cluster',
        type=int,
        default=None,
        choices=[0, 1, 2],
        help='强制指定判别类型时判定的簇（0/1/2），默认None表示自动决定（默认: None）'
    )
    
    args = parser.parse_args()
    
    # 验证事件文件是否存在
    events_json_path = Path(args.events_json)
    if not events_json_path.exists():
        print(f"错误: 事件JSON文件不存在: {events_json_path}")
        sys.exit(1)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("实测功能：事件分析")
    print("=" * 60)
    print(f"事件文件: {events_json_path}")
    print(f"输出目录: {output_dir}")
    print()
    
    try:
        # 初始化实测分析器
        # 如果用户指定了数据路径，使用指定的路径；否则使用默认的实测数据路径
        analyzer_kwargs = {
            'events_json_path': str(events_json_path),
            'models_dir': args.models_dir,
            'garch_params_path': args.garch_params_path,
        }
        
        if args.stock_data_path:
            analyzer_kwargs['stock_data_path'] = args.stock_data_path
        if args.factor_data_path:
            analyzer_kwargs['factor_data_path'] = args.factor_data_path
        if args.risk_free_rate_path:
            analyzer_kwargs['risk_free_rate_path'] = args.risk_free_rate_path
        
        analyzer = RealTestAnalyzer(**analyzer_kwargs)
        
        # 执行分析
        print("\n开始分析...")
        analysis_result = analyzer.analyze_from_json(force_cluster=args.force_cluster)
        
        # 生成报告
        print("\n生成报告...")
        report_generator = RealTestReportGenerator(output_dir=str(output_dir))
        report_files = report_generator.generate_report(analysis_result)
        
        # 输出结果摘要
        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)
        if args.force_cluster is not None:
            print(f"\n使用强制指定的聚类: {analysis_result['predicted_cluster']}")
        else:
            print(f"\n预测聚类: {analysis_result['predicted_cluster']}")
        print(f"聚类概率: 聚类0={analysis_result['predicted_cluster_proba']['cluster_0']:.3f}, "
              f"聚类1={analysis_result['predicted_cluster_proba']['cluster_1']:.3f}, "
              f"聚类2={analysis_result['predicted_cluster_proba']['cluster_2']:.3f}")
        
        if analysis_result.get('predicted_intensity') is not None:
            print(f"预测Event_Intensity: {analysis_result['predicted_intensity']:.6f}")
        
        portfolio_returns = analysis_result['portfolio_returns']
        cumulative_return = (1 + portfolio_returns).prod() - 1
        print(f"\n投资组合收益率:")
        print(f"  累计收益率: {cumulative_return * 100:.2f}%")
        print(f"  平均日收益率: {portfolio_returns.mean() * 100:.4f}%")
        print(f"  收益率标准差: {portfolio_returns.std() * 100:.4f}%")
        
        volatility_forecast = analysis_result['volatility_forecast']
        print(f"\n波动率预测:")
        print(f"  平均方差: {volatility_forecast.mean():.6f}")
        print(f"  平均波动率: {np.sqrt(volatility_forecast.mean()) * 100:.4f}%")
        
        print(f"\n报告文件:")
        for key, path in report_files.items():
            print(f"  {key}: {path}")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()


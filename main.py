"""事件驱动型投资分类及套利策略分析系统 - 主入口"""

from baycup.event_analyzer import EventAnalyzer


def main():
    """主函数示例"""
    print("事件强度与广度分析系统")
    print("=" * 50)
    print("\n使用示例:")
    print("  uv run python -m baycup.analyze \\")
    print('    --stock-codes "600000.SH,000001.SZ" \\')
    print('    --start-date "2024-12-01" \\')
    print('    --end-date "2025-01-15" \\')
    print("    --output output/event_analysis.csv")
    print("\n或使用Python API:")
    print("  from baycup.event_analyzer import EventAnalyzer")
    print("  analyzer = EventAnalyzer()")
    print("  result = analyzer.calculate_event_intensity_breadth(...)")
    print()


if __name__ == "__main__":
    main()

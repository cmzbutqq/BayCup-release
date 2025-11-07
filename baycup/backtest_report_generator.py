"""回测结果HTML报告生成模块"""

import json
import base64
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd


class BacktestReportGenerator:
    """回测结果HTML报告生成器"""
    
    @staticmethod
    def image_to_base64(image_path: Path) -> str:
        """
        将图片转换为base64编码
        
        Parameters
        ----------
        image_path : Path
            图片文件路径
            
        Returns
        -------
        str
            base64编码的图片字符串
        """
        try:
            with open(image_path, 'rb') as f:
                img_data = f.read()
                img_base64 = base64.b64encode(img_data).decode('utf-8')
                # 根据文件扩展名确定MIME类型
                ext = image_path.suffix.lower()
                mime_types = {
                    '.png': 'image/png',
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.gif': 'image/gif',
                }
                mime_type = mime_types.get(ext, 'image/png')
                return f"data:{mime_type};base64,{img_base64}"
        except Exception as e:
            print(f"警告: 无法读取图片 {image_path}: {e}")
            return ""
    
    @staticmethod
    def generate_html_report(
        output_dir: str,
        summary_df: Optional[pd.DataFrame] = None,
        analysis: Optional[Dict[str, Any]] = None,
        summary_stats: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        生成HTML报告
        
        Parameters
        ----------
        output_dir : str
            输出目录
        summary_df : pd.DataFrame, optional
            回测汇总DataFrame
        analysis : Dict[str, Any], optional
            详细分析结果
        summary_stats : Dict[str, Any], optional
            汇总统计结果
            
        Returns
        -------
        str
            HTML报告文件路径
        """
        output_path = Path(output_dir)
        plots_dir = output_path / 'plots'
        
        # 读取分析结果（如果未提供）
        if analysis is None:
            analysis_file = output_path / 'backtest_analysis.json'
            if analysis_file.exists():
                with open(analysis_file, 'r', encoding='utf-8') as f:
                    analysis = json.load(f)
        
        # 读取汇总统计（如果未提供）
        if summary_stats is None:
            stats_file = output_path / 'backtest_summary_stats.json'
            if stats_file.exists():
                with open(stats_file, 'r', encoding='utf-8') as f:
                    summary_stats = json.load(f)
        
        # 读取汇总DataFrame（如果未提供）
        if summary_df is None:
            summary_file = output_path / 'backtest_summary.csv'
            if summary_file.exists():
                summary_df = pd.read_csv(summary_file)
        
        # 生成HTML内容
        html_content = BacktestReportGenerator._generate_html_content(
            output_path=output_path,
            plots_dir=plots_dir,
            summary_df=summary_df,
            analysis=analysis,
            summary_stats=summary_stats,
        )
        
        # 保存HTML文件
        html_file = output_path / 'backtest_report.html'
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML报告已保存至: {html_file}")
        return str(html_file)
    
    @staticmethod
    def _generate_html_content(
        output_path: Path,
        plots_dir: Path,
        summary_df: Optional[pd.DataFrame],
        analysis: Optional[Dict[str, Any]],
        summary_stats: Optional[Dict[str, Any]],
    ) -> str:
        """生成HTML内容"""
        
        html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>回测结果报告</title>
    <style>
        body {
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2E86AB;
            border-bottom: 3px solid #2E86AB;
            padding-bottom: 10px;
        }
        h2 {
            color: #A23B72;
            margin-top: 30px;
            border-bottom: 2px solid #A23B72;
            padding-bottom: 8px;
        }
        h3 {
            color: #F18F01;
            margin-top: 20px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 14px;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }
        th {
            background-color: #2E86AB;
            color: white;
            font-weight: bold;
        }
        tr:nth-child(even) {
            background-color: #f9f9f9;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .stat-box {
            display: inline-block;
            margin: 10px;
            padding: 15px;
            background-color: #f0f0f0;
            border-radius: 5px;
            border-left: 4px solid #2E86AB;
            min-width: 200px;
        }
        .stat-label {
            font-size: 12px;
            color: #666;
            margin-bottom: 5px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #2E86AB;
        }
        .plot-container {
            margin: 30px 0;
            text-align: center;
        }
        .plot-container img {
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .plot-title {
            font-size: 16px;
            font-weight: bold;
            margin-bottom: 10px;
            color: #333;
        }
        .section {
            margin: 30px 0;
        }
        .cluster-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .cluster-box {
            padding: 15px;
            background-color: #f9f9f9;
            border-radius: 5px;
            border-left: 4px solid #A23B72;
        }
        .cluster-box h4 {
            margin-top: 0;
            color: #A23B72;
        }
        code {
            background-color: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>回测结果报告</h1>
"""
        
        # 添加汇总统计
        if summary_stats:
            html += """
        <div class="section">
            <h2>汇总统计</h2>
            <div class="stat-box">
                <div class="stat-label">总事件数</div>
                <div class="stat-value">""" + str(summary_stats.get('total_events', 0)) + """</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">平均收益率</div>
                <div class="stat-value">""" + f"{summary_stats.get('avg_return', 0):.2%}" + """</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">总收益率</div>
                <div class="stat-value">""" + f"{summary_stats.get('total_return', 0):.2%}" + """</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">平均夏普比率</div>
                <div class="stat-value">""" + f"{summary_stats.get('avg_sharpe_ratio', 0):.2f}" + """</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">平均胜率</div>
                <div class="stat-value">""" + f"{summary_stats.get('avg_win_rate', 0):.2%}" + """</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">总交易次数</div>
                <div class="stat-value">""" + str(summary_stats.get('total_trades', 0)) + """</div>
            </div>
        </div>
"""
        
        # 添加图表
        if plots_dir.exists():
            html += """
        <div class="section">
            <h2>可视化图表</h2>
"""
            
            plot_files = {
                'cumulative_returns.png': '累计收益曲线',
                'drawdown.png': '回撤曲线',
                'position_weights.png': '持仓权重变化',
                'return_distribution.png': '收益分布',
                'cluster_comparison.png': '聚类对比',
                'temporal_analysis.png': '时间序列分析',
                'trade_analysis.png': '交易行为分析',
            }
            
            for plot_file, plot_title in plot_files.items():
                plot_path = plots_dir / plot_file
                if plot_path.exists():
                    img_base64 = BacktestReportGenerator.image_to_base64(plot_path)
                    if img_base64:
                        html += f"""
            <div class="plot-container">
                <div class="plot-title">{plot_title}</div>
                <img src="{img_base64}" alt="{plot_title}">
            </div>
"""
        
        # 添加按聚类分组的统计
        if analysis and 'by_cluster' in analysis:
            html += """
        <div class="section">
            <h2>按聚类分组的统计</h2>
            <div class="cluster-stats">
"""
            
            for cluster_key, cluster_data in analysis['by_cluster'].items():
                cluster_num = cluster_key.replace('cluster_', '')
                html += f"""
                <div class="cluster-box">
                    <h4>簇{cluster_num}</h4>
                    <table>
                        <tr><td>事件数</td><td>{cluster_data.get('event_count', 0)}</td></tr>
                        <tr><td>活跃事件数</td><td>{cluster_data.get('active_event_count', 0)}</td></tr>
                        <tr><td>平均收益率</td><td>{cluster_data.get('avg_return', 0):.2%}</td></tr>
                        <tr><td>标准差</td><td>{cluster_data.get('std_return', 0):.4f}</td></tr>
                        <tr><td>中位数收益率</td><td>{cluster_data.get('median_return', 0):.2%}</td></tr>
                        <tr><td>平均夏普比率</td><td>{cluster_data.get('avg_sharpe_ratio', 0):.2f}</td></tr>
                        <tr><td>平均胜率</td><td>{cluster_data.get('avg_win_rate', 0):.2%}</td></tr>
                        <tr><td>平均交易次数</td><td>{cluster_data.get('avg_num_trades', 0):.1f}</td></tr>
                    </table>
                </div>
"""
            
            html += """
            </div>
        </div>
"""
        
        # 添加收益分布统计
        if analysis and 'return_distribution' in analysis:
            dist_data = analysis['return_distribution']
            if dist_data:
                html += """
        <div class="section">
            <h2>收益分布统计</h2>
            <table>
                <tr><th>指标</th><th>数值</th></tr>
"""
                metrics = [
                    ('样本数', 'count', None),
                    ('均值', 'mean', lambda x: f"{x:.2%}"),
                    ('标准差', 'std', lambda x: f"{x:.4f}"),
                    ('最小值', 'min', lambda x: f"{x:.2%}"),
                    ('最大值', 'max', lambda x: f"{x:.2%}"),
                    ('中位数', 'median', lambda x: f"{x:.2%}"),
                    ('5%分位数', 'percentile_5', lambda x: f"{x:.2%}"),
                    ('25%分位数', 'percentile_25', lambda x: f"{x:.2%}"),
                    ('75%分位数', 'percentile_75', lambda x: f"{x:.2%}"),
                    ('95%分位数', 'percentile_95', lambda x: f"{x:.2%}"),
                    ('偏度', 'skewness', lambda x: f"{x:.4f}"),
                    ('峰度', 'kurtosis', lambda x: f"{x:.4f}"),
                    ('VaR (95%)', 'var_95', lambda x: f"{x:.2%}"),
                    ('CVaR (95%)', 'cvar_95', lambda x: f"{x:.2%}"),
                    ('VaR (99%)', 'var_99', lambda x: f"{x:.2%}"),
                    ('CVaR (99%)', 'cvar_99', lambda x: f"{x:.2%}"),
                ]
                
                for label, key, formatter in metrics:
                    if key in dist_data and dist_data[key] is not None:
                        value = dist_data[key]
                        formatted_value = formatter(value) if formatter else str(value)
                        html += f"                <tr><td>{label}</td><td>{formatted_value}</td></tr>\n"
                
                html += """
            </table>
        </div>
"""
        
        # 添加交易行为统计
        if analysis and 'trade_behavior' in analysis:
            trade_data = analysis['trade_behavior']
            if trade_data:
                html += """
        <div class="section">
            <h2>交易行为统计</h2>
            <table>
                <tr><th>指标</th><th>数值</th></tr>
"""
                trade_metrics = [
                    ('总事件数', 'total_events', None),
                    ('有交易的事件数', 'events_with_trades', None),
                    ('平均交易次数', 'avg_trade_count', lambda x: f"{x:.1f}"),
                    ('中位数交易次数', 'median_trade_count', lambda x: f"{x:.1f}"),
                    ('最大交易次数', 'max_trade_count', None),
                    ('最小交易次数', 'min_trade_count', None),
                    ('总交易次数', 'total_trades', None),
                    ('平均交易成本', 'avg_transaction_cost', lambda x: f"{x:.6f}"),
                    ('总交易成本', 'total_transaction_cost', lambda x: f"{x:.6f}"),
                    ('平均持仓时间', 'avg_holding_period', lambda x: f"{x:.1f} 天"),
                    ('中位数持仓时间', 'median_holding_period', lambda x: f"{x:.1f} 天"),
                ]
                
                for label, key, formatter in trade_metrics:
                    if key in trade_data and trade_data[key] is not None:
                        value = trade_data[key]
                        formatted_value = formatter(value) if formatter else str(value)
                        html += f"                <tr><td>{label}</td><td>{formatted_value}</td></tr>\n"
                
                html += """
            </table>
        </div>
"""
        
        # 添加详细数据表格
        if summary_df is not None and not summary_df.empty:
            html += """
        <div class="section">
            <h2>详细数据</h2>
            <table>
                <thead>
                    <tr>
"""
            for col in summary_df.columns:
                html += f"                        <th>{col}</th>\n"
            
            html += """                    </tr>
                </thead>
                <tbody>
"""
            
            for idx, row in summary_df.iterrows():
                html += "                    <tr>\n"
                for col in summary_df.columns:
                    value = row[col]
                    if isinstance(value, float):
                        if 'return' in col.lower() or 'rate' in col.lower():
                            formatted_value = f"{value:.2%}"
                        else:
                            formatted_value = f"{value:.4f}"
                    else:
                        formatted_value = str(value)
                    html += f"                        <td>{formatted_value}</td>\n"
                html += "                    </tr>\n"
            
            html += """
                </tbody>
            </table>
        </div>
"""
        
        html += """
        <div class="section">
            <p style="text-align: center; color: #666; margin-top: 50px;">
                报告生成时间: <script>document.write(new Date().toLocaleString('zh-CN'));</script>
            </p>
        </div>
    </div>
</body>
</html>
"""
        
        return html


"""聚类分析命令行工具：计算轮廓系数、肘部法则和PCA载荷矩阵"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .event_clusterer import EventClusterer


def compute_silhouette(
    features_file: str,
    output_dir: str,
    k_min: int = 4,
    k_max: int = 10,
    use_pca: bool = False,
    pca_variance_threshold: float = 0.95,
):
    """计算轮廓系数和inertia"""
    features_path = Path(features_file)
    if not features_path.exists():
        print(f"错误: 特征文件不存在: {features_path}")
        return 1
    
    print("=" * 60)
    print("轮廓系数分析")
    print("=" * 60)
    print(f"\n正在从 {features_path} 加载特征...")
    features_df = pd.read_csv(features_path, encoding='utf-8-sig')
    print(f"已加载 {len(features_df)} 个事件，{len(features_df.columns) - 1} 个特征")
    
    # 创建聚类器并预处理特征
    clusterer = EventClusterer()
    print("\n正在预处理特征...")
    features_preprocessed = clusterer.preprocess_features(features_df)
    
    # 计算指标
    print(f"\n正在计算 K={k_min} 到 K={k_max} 的轮廓系数...")
    k_range = range(k_min, k_max + 1)
    result_data = clusterer.compute_clustering_metrics(
        features_preprocessed,
        k_range=k_range,
        use_pca=use_pca,
        variance_threshold=pca_variance_threshold,
    )
    
    # 输出结果
    print("\n" + "=" * 60)
    print("轮廓系数和Inertia分析结果:")
    print("=" * 60)
    for score_info in result_data['scores']:
        marker = " ← 最优" if score_info['k'] == result_data['best_k'] else ""
        print(f"  K={score_info['k']}: 轮廓系数={score_info['silhouette_score']:.4f}, Inertia={score_info['inertia']:.2f}{marker}")
    print(f"\n最优K值（基于轮廓系数）: {result_data['best_k']} (轮廓系数={result_data['best_score']:.4f})")
    
    # 保存结果
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 调整结果数据的键名以匹配原有格式
    result_data_save = {
        'best_k_silhouette': result_data['best_k'],
        'best_silhouette_score': result_data['best_score'],
        'scores': result_data['scores'],
        'n_samples': result_data['n_samples'],
        'feature_dimension': result_data['feature_dimension'],
        'use_pca': result_data['use_pca'],
    }
    
    if use_pca and clusterer.pca is not None:
        result_data_save['pca_variance_threshold'] = float(pca_variance_threshold)
        result_data_save['n_pca_components'] = result_data['feature_dimension']
        # 计算累积解释方差
        cumsum_var = pd.Series(clusterer.pca.explained_variance_ratio_).cumsum()
        result_data_save['cumulative_variance'] = float(cumsum_var.iloc[-1])
    
    output_file = output_path / "clustering_metrics.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data_save, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至: {output_file}")
    
    # 为了向后兼容，也保存到旧的文件名
    output_file_legacy = output_path / "silhouette_scores.json"
    with open(output_file_legacy, 'w', encoding='utf-8') as f:
        json.dump(result_data_save, f, indent=2, ensure_ascii=False)
    
    # 保存为文本文件
    text_file = output_path / "silhouette_scores.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        f.write("轮廓系数分析结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"样本数: {result_data['n_samples']}\n")
        f.write(f"特征维度: {result_data['feature_dimension']}\n")
        f.write(f"使用PCA: {result_data['use_pca']}\n")
        if use_pca and clusterer.pca is not None:
            f.write(f"PCA主成分数: {result_data['feature_dimension']}\n")
            cumsum_var = pd.Series(clusterer.pca.explained_variance_ratio_).cumsum()
            f.write(f"累积解释方差: {cumsum_var.iloc[-1]:.4f}\n")
        f.write(f"K值范围: {k_min} - {k_max}\n\n")
        
        f.write("各K值的轮廓系数和Inertia:\n")
        for score_info in result_data['scores']:
            marker = " ← 最优（轮廓系数）" if score_info['k'] == result_data['best_k'] else ""
            f.write(f"  K={score_info['k']}: 轮廓系数={score_info['silhouette_score']:.4f}, Inertia={score_info['inertia']:.2f}{marker}\n")
        
        f.write(f"\n最优K值（基于轮廓系数）: {result_data['best_k']} (轮廓系数={result_data['best_score']:.4f})\n")
    
    print(f"文本结果已保存至: {text_file}")
    
    print("\n" + "=" * 60)
    print("轮廓系数分析完成！")
    print("=" * 60)
    
    return 0


def plot_elbow(
    features_file: str,
    output_dir: str,
    k_min: int = 2,
    k_max: int = 9,
    use_pca: bool = False,
    pca_variance_threshold: float = 0.95,
):
    """绘制肘部法则图"""
    features_path = Path(features_file)
    if not features_path.exists():
        print(f"错误: 特征文件不存在: {features_path}")
        return 1
    
    print("=" * 60)
    print("肘部法则分析")
    print("=" * 60)
    print(f"\n正在从 {features_path} 加载特征...")
    features_df = pd.read_csv(features_path, encoding='utf-8-sig')
    print(f"已加载 {len(features_df)} 个事件，{len(features_df.columns) - 1} 个特征")
    
    # 创建聚类器并预处理特征
    clusterer = EventClusterer()
    print("\n正在预处理特征...")
    features_preprocessed = clusterer.preprocess_features(features_df)
    
    # 绘制肘部法则图
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 肘部法则使用K=2到9的范围
    elbow_k_min = 2
    elbow_k_max = 9
    print(f"\n正在计算 K={elbow_k_min} 到 K={elbow_k_max} 的簇内平方误差和（Inertia）...")
    k_range_elbow = range(elbow_k_min, elbow_k_max + 1)
    save_path = str(output_path / "elbow_method.png")
    
    inertia_data = clusterer.plot_elbow_method(
        features_preprocessed,
        k_range=k_range_elbow,
        use_pca=use_pca,
        variance_threshold=pca_variance_threshold,
        save_path=save_path,
    )
    
    # 计算并显示下降率
    print("\n各K值的Inertia下降情况:")
    for i, data in enumerate(inertia_data['inertia_data']):
        if i == 0:
            print(f"  K={data['k']}: Inertia={data['inertia']:.2f}")
        else:
            print(f"  K={data['k']}: Inertia={data['inertia']:.2f} (下降 {data['decrease']:.2f}, {data['decrease_rate']:.2f}%)")
    
    # 保存JSON文件
    result_data = {
        'inertia_data': inertia_data['inertia_data'],
        'n_samples': inertia_data['n_samples'],
        'feature_dimension': inertia_data['feature_dimension'],
        'use_pca': inertia_data['use_pca'],
    }
    
    if use_pca and clusterer.pca is not None:
        result_data['pca_variance_threshold'] = float(pca_variance_threshold)
        result_data['n_pca_components'] = inertia_data['feature_dimension']
        cumsum_var = pd.Series(clusterer.pca.explained_variance_ratio_).cumsum()
        result_data['cumulative_variance'] = float(cumsum_var.iloc[-1])
    
    json_file = output_path / "elbow_method_data.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)
    print(f"\nInertia数据已保存至: {json_file}")
    
    print("\n" + "=" * 60)
    print("肘部法则分析完成！")
    print("=" * 60)
    print(f"\n提示: 观察图中曲线，寻找Inertia下降明显变缓的'肘部'点，")
    print(f"      该点对应的K值通常是较好的聚类数量选择。")
    
    return 0


def plot_pca_loadings(
    features_file: str,
    output_dir: str,
    pca_variance_threshold: float = 0.95,
    n_components: int = None,
):
    """计算并可视化PCA载荷矩阵"""
    features_path = Path(features_file)
    if not features_path.exists():
        print(f"错误: 特征文件不存在: {features_path}")
        return 1
    
    print("=" * 60)
    print("PCA载荷矩阵分析")
    print("=" * 60)
    print(f"\n正在从 {features_path} 加载特征...")
    features_df = pd.read_csv(features_path, encoding='utf-8-sig')
    print(f"已加载 {len(features_df)} 个事件，{len(features_df.columns) - 1} 个特征")
    
    # 创建聚类器并预处理特征
    clusterer = EventClusterer()
    print("\n正在预处理特征...")
    features_preprocessed = clusterer.preprocess_features(features_df)
    
    # 计算并绘制载荷矩阵
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\n正在执行PCA降维和载荷矩阵计算...")
    save_path = str(output_path / "pca_loadings_heatmap.png")
    
    loadings_df, stats_data = clusterer.compute_and_plot_pca_loadings(
        features_preprocessed,
        variance_threshold=pca_variance_threshold,
        n_components=n_components,
        save_path=save_path,
    )
    
    # 保存载荷矩阵CSV
    csv_file = output_path / "pca_loadings_matrix.csv"
    loadings_df.to_csv(csv_file, encoding='utf-8-sig')
    print(f"\n载荷矩阵已保存至: {csv_file}")
    
    # 保存统计信息JSON
    json_file = output_path / "pca_loadings_stats.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    print(f"统计信息已保存至: {json_file}")
    
    # 打印每个主成分的主要贡献特征
    print("\n各主成分的主要贡献特征:")
    for i in range(min(5, stats_data['n_components'])):
        pc_name = f'PC{i+1}'
        pc_info = stats_data['loadings_summary'][pc_name]
        print(f"\n  {pc_name} (解释方差: {pc_info['explained_variance_ratio']:.2%}):")
        print(f"    主要贡献特征: {pc_info['max_loading_feature']} (载荷值: {pc_info['max_loading_value']:.3f})")
    
    print("\n" + "=" * 60)
    print("PCA载荷矩阵分析完成！")
    print("=" * 60)
    
    return 0


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="聚类分析工具：计算轮廓系数、肘部法则和PCA载荷矩阵",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "command",
        choices=['silhouette', 'elbow', 'pca-loadings', 'all'],
        help="要执行的命令：silhouette（轮廓系数）、elbow（肘部法则）、pca-loadings（PCA载荷矩阵）、all（全部）",
    )
    
    parser.add_argument(
        "--features-file",
        type=str,
        default="output/second_round/features.csv",
        help="特征文件路径（默认：output/second_round/features.csv）",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/second_round",
        help="输出目录（默认：output/second_round）",
    )
    
    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        help="K值范围最小值（轮廓系数默认：2，肘部法则固定为2）",
    )
    
    parser.add_argument(
        "--k-max",
        type=int,
        default=10,
        help="K值范围最大值（默认：10，肘部法则默认：9）",
    )
    
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="使用PCA降维后的特征",
    )
    
    parser.add_argument(
        "--pca-variance-threshold",
        type=float,
        default=0.95,
        help="PCA解释方差阈值（默认：0.95）",
    )
    
    parser.add_argument(
        "--n-components",
        type=int,
        default=None,
        help="PCA载荷矩阵要显示的主成分数量（默认：使用variance_threshold确定）",
    )
    
    args = parser.parse_args()
    
    try:
        if args.command == 'silhouette' or args.command == 'all':
            ret = compute_silhouette(
                args.features_file,
                args.output_dir,
                args.k_min,
                args.k_max,
                args.use_pca,
                args.pca_variance_threshold,
            )
            if ret != 0 and args.command != 'all':
                return ret
        
        if args.command == 'elbow' or args.command == 'all':
            ret = plot_elbow(
                args.features_file,
                args.output_dir,
                args.k_min,
                args.k_max,
                args.use_pca,
                args.pca_variance_threshold,
            )
            if ret != 0 and args.command != 'all':
                return ret
        
        if args.command == 'pca-loadings' or args.command == 'all':
            ret = plot_pca_loadings(
                args.features_file,
                args.output_dir,
                args.pca_variance_threshold,
                args.n_components,
            )
            if ret != 0 and args.command != 'all':
                return ret
        
        return 0
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())


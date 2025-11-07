"""第二轮分析模块：基于已有核函数结果进行特征提取和聚类分析"""

import argparse
import json
import re
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import pandas as pd
import numpy as np

from .event_clusterer import EventClusterer
from .feature_extractor import EventFeatureExtractor
from .distribution_fitter import fit_distributions_for_clusters
from .visualizer import EventVisualizer


class SecondRoundAnalyzer:
    """第二轮分析器"""
    
    def __init__(self):
        self.clusterer = EventClusterer()
        self.feature_extractor = EventFeatureExtractor()
    
    @staticmethod
    def load_events_from_csv(
        events_dir: str,
        min_event_id: Optional[int] = None,
        max_event_id: Optional[int] = None,
    ) -> Dict[int, pd.DataFrame]:
        """
        从CSV文件加载所有事件的结果
        
        Parameters
        ----------
        events_dir : str
            事件结果目录路径
        min_event_id : Optional[int], default=None
            最小事件ID（包含）
        max_event_id : Optional[int], default=None
            最大事件ID（包含）
        
        Returns
        -------
        Dict[int, pd.DataFrame]
            事件ID到结果DataFrame的字典
        """
        events_dir_path = Path(events_dir)
        if not events_dir_path.exists():
            raise ValueError(f"事件结果目录不存在: {events_dir}")
        
        events_dict = {}
        
        # 查找所有event_*.csv文件
        pattern = re.compile(r'event_(\d+)_\d+\.csv')
        
        for csv_file in events_dir_path.glob('event_*.csv'):
            match = pattern.match(csv_file.name)
            if match:
                event_id = int(match.group(1))
                
                # 过滤事件ID范围
                if min_event_id is not None and event_id < min_event_id:
                    continue
                if max_event_id is not None and event_id > max_event_id:
                    continue
                
                try:
                    df = pd.read_csv(csv_file, encoding='utf-8-sig')
                    # 确保date列是datetime类型
                    if 'date' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                    events_dict[event_id] = df
                    print(f"已加载事件 {event_id}: {csv_file.name} ({len(df)} 行)")
                except Exception as e:
                    print(f"警告: 加载事件 {event_id} 失败 ({csv_file.name}): {e}")
                    continue
        
        print(f"\n总共加载了 {len(events_dict)} 个事件")
        return events_dict
    
    def extract_features_for_all_events(
        self,
        events_dict: Dict[int, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        批量提取所有事件的特征
        
        Parameters
        ----------
        events_dict : Dict[int, pd.DataFrame]
            事件ID到结果DataFrame的字典
        
        Returns
        -------
        pd.DataFrame
            特征矩阵，每行对应一个事件，每列对应一个特征
        """
        return self.feature_extractor.extract_features_for_multiple_events(events_dict)
    
    def perform_clustering(
        self,
        features_df: pd.DataFrame,
        use_pca: bool = True,
        variance_threshold: float = 0.95,
        n_clusters: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray, EventClusterer, pd.DataFrame]:
        """
        执行聚类分析
        
        Parameters
        ----------
        features_df : pd.DataFrame
            特征矩阵（包含event_id列）
        use_pca : bool, default=True
            是否使用PCA降维
        variance_threshold : float, default=0.95
            PCA解释方差阈值
        n_clusters : Optional[int], default=None
            手动指定聚类数量，如果为None则自动确定
        
        Returns
        -------
        Tuple[pd.DataFrame, np.ndarray, EventClusterer]
            (带聚类标签的特征矩阵, 聚类标签数组, 聚类器实例)
        """
        # 预处理特征
        print("\n正在预处理特征...")
        features_preprocessed = self.clusterer.preprocess_features(features_df)
        
        # 执行聚类
        print("正在执行聚类分析...")
        clustering_df, labels = self.clusterer.cluster(
            feature_matrix=features_preprocessed,
            n_clusters=n_clusters,
            use_pca=use_pca,
            variance_threshold=variance_threshold,
        )
        
        return clustering_df, labels, self.clusterer, features_preprocessed
    
    def save_results(
        self,
        output_dir: str,
        features_df: pd.DataFrame,
        clustering_df: pd.DataFrame,
        clusterer: EventClusterer,
        labels: np.ndarray,
        features_preprocessed: Optional[pd.DataFrame] = None,
        compute_metrics: bool = False,
        k_min: int = 4,
        k_max: int = 10,
        skip_pca_loadings: bool = False,
        pca_variance_threshold: float = 0.95,
    ):
        """
        保存所有结果文件
        
        Parameters
        ----------
        output_dir : str
            输出目录
        features_df : pd.DataFrame
            特征矩阵
        clustering_df : pd.DataFrame
            带聚类标签的特征矩阵
        clusterer : EventClusterer
            聚类器实例
        labels : np.ndarray
            聚类标签数组
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存特征矩阵
        features_file = output_path / "features.csv"
        features_df.to_csv(features_file, index=False, encoding='utf-8-sig')
        print(f"\n特征矩阵已保存至: {features_file}")
        
        # 如果使用了PCA，计算PCA特征并添加到聚类结果中
        clustering_df_with_pca = clustering_df.copy()
        X_pca = None
        if clusterer.pca is not None and features_preprocessed is not None:
            # 使用预处理后的特征数据进行PCA transform
            # 排除非数值列和event_id
            numeric_cols = features_preprocessed.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id（虽然preprocess_features应该已经排除了，但为了保险再检查一次）
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            features_for_pca = features_preprocessed[numeric_cols].values
            
            # 使用已fit的PCA模型进行transform
            X_pca = clusterer.pca.transform(features_for_pca)
            
            # 创建所有PCA特征DataFrame（保留所有主成分）
            n_components = X_pca.shape[1]
            pca_df_all = pd.DataFrame(
                X_pca,
                columns=[f'PC{i+1}' for i in range(n_components)],
                index=clustering_df_with_pca.index
            )
            
            # 将PCA特征列添加到聚类结果中（在cluster_label之前插入）
            # 先找到cluster_label的位置
            if 'cluster_label' in clustering_df_with_pca.columns:
                col_list = clustering_df_with_pca.columns.tolist()
                cluster_label_idx = col_list.index('cluster_label')
                # 重新构造DataFrame：原始列（到cluster_label之前）+ PCA特征 + cluster_label + 其他列（如果有）
                parts_to_concat = [
                    clustering_df_with_pca[col_list[:cluster_label_idx]],
                    pca_df_all,
                    clustering_df_with_pca[['cluster_label']]
                ]
                if cluster_label_idx + 1 < len(col_list):
                    parts_to_concat.append(clustering_df_with_pca[col_list[cluster_label_idx + 1:]])
                clustering_df_with_pca = pd.concat(parts_to_concat, axis=1)
            else:
                # 如果还没有cluster_label，直接追加
                clustering_df_with_pca = pd.concat([clustering_df_with_pca, pca_df_all], axis=1)
            
            print(f"已添加 {n_components} 个PCA特征列到聚类结果中")
        
        # 保存聚类结果
        clustering_file = output_path / "clustering_results.csv"
        clustering_df_with_pca.to_csv(clustering_file, index=False, encoding='utf-8-sig')
        print(f"聚类结果已保存至: {clustering_file}")
        
        # 保存PCA可视化
        if X_pca is not None:
            # 使用已计算的PCA特征（取前三个主成分用于三维可视化）
            n_components_viz = min(3, X_pca.shape[1])
            pca_df = pd.DataFrame(
                X_pca[:, :n_components_viz],
                columns=[f'PC{i+1}' for i in range(n_components_viz)]
            )
            
            pca_viz_file = output_path / "pca_visualization.png"
            clusterer.visualize_pca(pca_df, labels, str(pca_viz_file), use_3d=True)
        
        # 保存聚类统计信息
        stats_file = output_path / "clustering_stats.txt"
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write("第二轮分析聚类统计信息\n")
            f.write("=" * 50 + "\n\n")
            
            # 基本统计
            f.write(f"总事件数: {len(clustering_df)}\n")
            f.write(f"聚类数量: {len(np.unique(labels))}\n\n")
            
            # 每个聚类的样本数
            f.write("各聚类样本数:\n")
            unique_labels, counts = np.unique(labels, return_counts=True)
            for label, count in zip(unique_labels, counts):
                f.write(f"  聚类 {label}: {count} 个事件\n")
            
            # PCA信息
            if clusterer.pca is not None:
                f.write("\nPCA信息:\n")
                n_components = len(clusterer.pca.explained_variance_ratio_)
                f.write(f"  总主成分数量: {n_components}\n")
                # 计算累积解释方差
                cumulative_var = np.cumsum(clusterer.pca.explained_variance_ratio_)
                # 找到达到阈值的主成分数量
                threshold = 0.95
                n_components_threshold = np.argmax(cumulative_var >= threshold) + 1
                if n_components_threshold == 0:
                    n_components_threshold = n_components
                f.write(f"  达到95%解释方差所需主成分数: {n_components_threshold}\n")
                if n_components_threshold <= len(cumulative_var):
                    f.write(f"  累积解释方差: {cumulative_var[n_components_threshold - 1]:.4f}\n")
            
            # 特征统计（排除event_id）
            f.write("\n特征统计:\n")
            numeric_cols = clustering_df.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id（不参与分析和聚类）
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            for col in numeric_cols[:10]:  # 只显示前10个特征
                f.write(f"  {col}: mean={clustering_df[col].mean():.4f}, std={clustering_df[col].std():.4f}\n")
        
        print(f"聚类统计信息已保存至: {stats_file}")
        
        # 可选：计算聚类评估指标
        if compute_metrics and features_preprocessed is not None:
            print("\n正在计算聚类评估指标...")
            try:
                # 计算轮廓系数和inertia（使用k_min到k_max的范围）
                metrics_data = clusterer.compute_clustering_metrics(
                    features_preprocessed,
                    k_range=range(k_min, k_max + 1),
                    use_pca=(clusterer.pca is not None),
                    variance_threshold=0.95,
                )
                
                metrics_file = output_path / "clustering_metrics.json"
                metrics_save = {
                    'best_k_silhouette': metrics_data['best_k'],
                    'best_silhouette_score': metrics_data['best_score'],
                    'scores': metrics_data['scores'],
                    'n_samples': metrics_data['n_samples'],
                    'feature_dimension': metrics_data['feature_dimension'],
                    'use_pca': metrics_data['use_pca'],
                }
                
                if clusterer.pca is not None:
                    cumsum_var = np.cumsum(clusterer.pca.explained_variance_ratio_)
                    metrics_save['pca_variance_threshold'] = 0.95
                    metrics_save['n_pca_components'] = metrics_data['feature_dimension']
                    metrics_save['cumulative_variance'] = float(cumsum_var[-1])
                
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    json.dump(metrics_save, f, indent=2, ensure_ascii=False)
                print(f"聚类评估指标已保存至: {metrics_file}")
                
                # 绘制肘部法则图（固定使用K=2到9的范围）
                elbow_file = output_path / "elbow_method.png"
                clusterer.plot_elbow_method(
                    features_preprocessed,
                    k_range=range(2, 10),
                    use_pca=(clusterer.pca is not None),
                    variance_threshold=0.95,
                    save_path=str(elbow_file),
                )
                
            except Exception as e:
                print(f"警告: 计算聚类评估指标时出错: {e}")
        
        # 生成PCA载荷矩阵分析（如果使用PCA且未跳过）
        if not skip_pca_loadings and clusterer.pca is not None and features_preprocessed is not None:
            print("\n正在生成PCA载荷因子分析表和图表...")
            try:
                output_path = Path(output_dir)
                
                # 使用已执行过PCA的clusterer计算载荷矩阵
                save_path = str(output_path / "pca_loadings_heatmap.png")
                loadings_df, stats_data = clusterer.compute_and_plot_pca_loadings(
                    features_preprocessed,
                    variance_threshold=pca_variance_threshold,
                    n_components=None,  # 使用所有达到阈值的主成分
                    save_path=save_path,
                )
                
                # 保存载荷矩阵CSV（优化格式，将解释方差比作为单独的列）
                csv_file = output_path / "pca_loadings_matrix.csv"
                # 创建一个更易读的版本用于CSV保存
                loadings_df_for_csv = loadings_df.copy()
                # 提取主成分名称和解释方差比
                pc_names = []
                explained_var_ratios = []
                for idx in loadings_df.index:
                    # 索引格式为 "PC{i+1}\n({explained_variance_ratios[i]:.1%})"
                    parts = idx.split('\n')
                    pc_names.append(parts[0])
                    if len(parts) > 1:
                        var_str = parts[1].strip('()')
                        explained_var_ratios.append(float(var_str.rstrip('%')) / 100)
                    else:
                        explained_var_ratios.append(0.0)
                
                # 重新设置索引为纯主成分名称
                loadings_df_for_csv.index = pc_names
                # 在特征列之前插入解释方差比列
                loadings_df_for_csv.insert(0, 'explained_variance_ratio', explained_var_ratios)
                loadings_df_for_csv.to_csv(csv_file, encoding='utf-8-sig', float_format='%.6f')
                print(f"PCA载荷因子分析表已保存至: {csv_file}")
                
                # 保存统计信息JSON
                json_file = output_path / "pca_loadings_stats.json"
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(stats_data, f, indent=2, ensure_ascii=False)
                print(f"PCA载荷矩阵统计信息已保存至: {json_file}")
                
                # 打印每个主成分的主要贡献特征
                print("\n各主成分的主要贡献特征:")
                for i in range(min(5, stats_data['n_components'])):
                    pc_name = f'PC{i+1}'
                    if pc_name in stats_data['loadings_summary']:
                        pc_info = stats_data['loadings_summary'][pc_name]
                        print(f"\n  {pc_name} (解释方差: {pc_info['explained_variance_ratio']:.2%}):")
                        print(f"    主要贡献特征: {pc_info['max_loading_feature']} (载荷值: {pc_info['max_loading_value']:.3f})")
                
            except Exception as e:
                print(f"警告: 生成PCA载荷矩阵时出错: {e}")
                import traceback
                traceback.print_exc()
    
    def fit_and_save_distributions(
        self,
        output_dir: str,
        clustering_df: pd.DataFrame,
        events_dict: Dict[int, pd.DataFrame],
    ):
        """
        执行分布拟合并保存结果
        
        Parameters
        ----------
        output_dir : str
            输出目录
        clustering_df : pd.DataFrame
            带聚类标签的特征矩阵
        events_dict : Dict[int, pd.DataFrame]
            事件ID到结果DataFrame的字典
        """
        output_path = Path(output_dir)
        
        # 按聚类类别提取数据
        print("\n正在按聚类类别提取数据...")
        cluster_data = self.extract_data_by_cluster(clustering_df, events_dict)
        
        # 执行分布拟合
        print("正在执行分布拟合...")
        distribution_fits = fit_distributions_for_clusters(cluster_data)
        
        # 保存分布拟合结果
        distribution_file = output_path / "distribution_fits.json"
        
        # 将numpy类型转换为Python原生类型，以便JSON序列化
        def convert_key_to_serializable(key):
            """转换字典键为可序列化类型"""
            if isinstance(key, (np.integer, np.int64, np.int32, np.int16, np.int8)):
                return int(key)
            elif isinstance(key, (np.floating, np.float64, np.float32, np.float16)):
                return float(key) if not np.isnan(key) else None
            elif isinstance(key, (str, int, float, bool)) or key is None:
                return key
            else:
                return str(key)
        
        def convert_to_json_serializable(obj):
            if isinstance(obj, dict):
                # 转换键和值
                return {convert_key_to_serializable(k): convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
                return float(obj) if not np.isnan(obj) else None
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, datetime):
                return obj.isoformat()
            elif obj is None or isinstance(obj, (str, int, float, bool)):
                return obj
            else:
                return str(obj)
        
        serializable_fits = convert_to_json_serializable(distribution_fits)
        
        with open(distribution_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_fits, f, indent=2, ensure_ascii=False)
        
        print(f"分布拟合结果已保存至: {distribution_file}")
        
        # 生成分布拟合可视化图表
        EventVisualizer.plot_all_distributions(
            cluster_data=cluster_data,
            distribution_fits=distribution_fits,
            output_dir=str(output_path),
            dpi=300,
        )
        
        # 打印拟合摘要
        print("\n分布拟合摘要:")
        for cluster_id, fits in distribution_fits.items():
            print(f"\n  聚类 {cluster_id}:")
            if fits.get('occurrence_dist'):
                occ = fits['occurrence_dist']
                if 'error' not in occ:
                    print(f"    事件发生分布: {occ.get('distribution_type', 'N/A')}")
                    if 'lambda' in occ:
                        print(f"      lambda = {occ['lambda']:.4f}")
                else:
                    print(f"    事件发生分布: {occ.get('error', 'Unknown error')}")
            else:
                print(f"    事件发生分布: 样本数不足")
            
            if fits.get('duration_dist'):
                dur = fits['duration_dist']
                if 'error' not in dur:
                    print(f"    持续时间分布: {dur.get('distribution_type', 'N/A')}")
                    if 'shape' in dur:
                        print(f"      shape = {dur['shape']:.4f}, scale = {dur['scale']:.4f}")
                    elif 'lambda' in dur:
                        print(f"      lambda = {dur['lambda']:.4f}")
                    elif 'mu' in dur:
                        print(f"      mu = {dur['mu']:.4f}, sigma = {dur['sigma']:.4f}")
                    if 'aic' in dur:
                        print(f"      AIC = {dur['aic']:.2f}")
                else:
                    print(f"    持续时间分布: {dur.get('error', 'Unknown error')}")
            else:
                print(f"    持续时间分布: 样本数不足")
    
    def extract_data_by_cluster(
        self,
        clustering_df: pd.DataFrame,
        events_dict: Dict[int, pd.DataFrame],
    ) -> Dict[int, Dict]:
        """
        按聚类类别提取事件数据
        
        Parameters
        ----------
        clustering_df : pd.DataFrame
            带聚类标签的特征矩阵（包含event_id和cluster_label列）
        events_dict : Dict[int, pd.DataFrame]
            事件ID到结果DataFrame的字典
        
        Returns
        -------
        Dict[int, Dict]
            {
                cluster_id: {
                    'start_dates': [...],
                    'durations': [...],
                    'event_ids': [...]
                }
            }
        """
        cluster_data = {}
        
        if 'cluster_label' not in clustering_df.columns:
            raise ValueError("clustering_df必须包含cluster_label列")
        if 'event_id' not in clustering_df.columns:
            raise ValueError("clustering_df必须包含event_id列")
        
        for cluster_id in clustering_df['cluster_label'].unique():
            cluster_events = clustering_df[clustering_df['cluster_label'] == cluster_id]
            event_ids = cluster_events['event_id'].tolist()
            
            start_dates = []
            durations = []
            valid_event_ids = []
            
            for event_id in event_ids:
                if event_id in events_dict:
                    event_df = events_dict[event_id]
                    if not event_df.empty and 'date' in event_df.columns:
                        # 获取开始日期
                        start_date = pd.to_datetime(event_df['date']).min()
                        start_dates.append(start_date)
                        
                        # 计算持续时间（交易日数）
                        duration = len(event_df)
                        durations.append(duration)
                        valid_event_ids.append(event_id)
            
            cluster_data[cluster_id] = {
                'start_dates': start_dates,
                'durations': durations,
                'event_ids': valid_event_ids,
            }
        
        return cluster_data
    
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


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="第二轮分析：基于已有核函数结果进行特征提取和聚类分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--events-dir",
        type=str,
        default="output/events",
        help="事件结果目录（默认：output/events）",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/second_round",
        help="输出目录（默认：output/second_round）",
    )
    
    parser.add_argument(
        "--min-event-id",
        type=int,
        default=None,
        help="最小事件ID（可选）",
    )
    
    parser.add_argument(
        "--max-event-id",
        type=int,
        default=None,
        help="最大事件ID（可选）",
    )
    
    parser.add_argument(
        "--pca-variance-threshold",
        type=float,
        default=0.95,
        help="PCA解释方差阈值（默认：0.95）",
    )
    
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=4,
        help="聚类数量（默认：4）",
    )
    
    parser.add_argument(
        "--no-pca",
        action="store_true",
        help="不使用PCA降维",
    )
    
    parser.add_argument(
        "--no-compute-metrics",
        action="store_true",
        help="跳过计算聚类评估指标（轮廓系数、肘部法则等，默认：启用）",
    )
    
    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        help="聚类评估时的K值范围最小值（默认：2，用于轮廓系数分析）",
    )
    
    parser.add_argument(
        "--k-max",
        type=int,
        default=10,
        help="聚类评估时的K值范围最大值（默认：10，用于轮廓系数分析）",
    )
    
    parser.add_argument(
        "--skip-pca-loadings",
        action="store_true",
        help="跳过PCA载荷矩阵分析（默认：自动生成）",
    )
    
    args = parser.parse_args()
    
    # 创建输出目录并备份旧内容
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 备份并清空输出目录
    SecondRoundAnalyzer._backup_and_clear_output(output_path)
    
    # 创建分析器
    analyzer = SecondRoundAnalyzer()
    
    try:
        # 步骤1: 加载事件数据
        print("=" * 60)
        print("第二轮分析：特征提取与聚类")
        print("=" * 60)
        print(f"\n正在从 {args.events_dir} 加载事件数据...")
        events_dict = analyzer.load_events_from_csv(
            events_dir=args.events_dir,
            min_event_id=args.min_event_id,
            max_event_id=args.max_event_id,
        )
        
        if not events_dict:
            print("错误: 没有找到任何事件数据")
            return 1
        
        # 步骤2: 提取特征
        print("\n正在提取特征...")
        features_df = analyzer.extract_features_for_all_events(events_dict)
        print(f"特征提取完成，共 {len(features_df)} 个事件，{len(features_df.columns) - 1} 个特征")
        
        # 步骤3: 执行聚类
        clustering_df, labels, clusterer, features_preprocessed = analyzer.perform_clustering(
            features_df=features_df,
            use_pca=not args.no_pca,
            variance_threshold=args.pca_variance_threshold,
            n_clusters=args.n_clusters,
        )
        
        # 步骤4: 保存结果（包括PCA载荷矩阵分析）
        print("\n正在保存结果...")
        # 默认启用 compute_metrics（除非用户明确指定 --no-compute-metrics）
        compute_metrics = not args.no_compute_metrics
        analyzer.save_results(
            output_dir=args.output_dir,
            features_df=features_df,
            clustering_df=clustering_df,
            clusterer=clusterer,
            labels=labels,
            features_preprocessed=features_preprocessed,
            compute_metrics=compute_metrics,
            k_min=args.k_min,
            k_max=args.k_max,
            skip_pca_loadings=args.skip_pca_loadings,
            pca_variance_threshold=args.pca_variance_threshold,
        )
        
        # 步骤5: 执行分布拟合
        analyzer.fit_and_save_distributions(
            output_dir=args.output_dir,
            clustering_df=clustering_df,
            events_dict=events_dict,
        )
        
        print("\n" + "=" * 60)
        print("第二轮分析完成！")
        print("=" * 60)
        
        return 0
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

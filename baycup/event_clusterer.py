"""事件聚类模块"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, Tuple, List, Dict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 设置字体（使用英文标签，避免中文字体问题）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class EventClusterer:
    """事件聚类器"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = None
        self.feature_names = None
    
    def preprocess_features(
        self,
        feature_matrix: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        特征预处理：缺失值填充（中位数）和标准化
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵，每行一个事件，每列一个特征
        
        Returns
        -------
        pd.DataFrame
            预处理后的特征矩阵
        """
        # 复制数据框
        df = feature_matrix.copy()
        
        # 排除非数值列和event_id（event_id虽然为数值类型，但不应该参与分析和聚类）
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # 明确排除event_id
        if 'event_id' in numeric_cols:
            numeric_cols.remove('event_id')
        non_numeric_cols = [col for col in df.columns if col not in numeric_cols]
        
        # 保存非数值列和event_id（如果有）
        excluded_cols = non_numeric_cols.copy()
        if 'event_id' in df.columns and 'event_id' not in excluded_cols:
            excluded_cols.append('event_id')
        excluded_data = df[excluded_cols] if excluded_cols else None
        
        # 对数值列进行缺失值填充（使用中位数）
        df_numeric = df[numeric_cols].copy()
        df_numeric = df_numeric.fillna(df_numeric.median())
        
        # StandardScaler标准化
        scaled_array = self.scaler.fit_transform(df_numeric)
        df_scaled = pd.DataFrame(scaled_array, columns=numeric_cols, index=df.index)
        
        # 保存特征名称
        self.feature_names = numeric_cols
        
        # 合并排除的列（如果有，包括event_id）
        if excluded_data is not None:
            df_scaled = pd.concat([excluded_data.reset_index(drop=True), df_scaled], axis=1)
        
        return df_scaled
    
    def perform_pca(
        self,
        feature_matrix: pd.DataFrame,
        variance_threshold: float = 0.95,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        PCA降维
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            预处理后的特征矩阵
        variance_threshold : float, default=0.95
            累积解释方差阈值
        
        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame]
            (降维后的特征矩阵, 解释方差比DataFrame)
        """
        # 排除非数值列和event_id
        numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
        # 明确排除event_id（不参与PCA降维）
        if 'event_id' in numeric_cols:
            numeric_cols.remove('event_id')
        X = feature_matrix[numeric_cols].values
        
        # 执行PCA
        self.pca = PCA()
        X_pca = self.pca.fit_transform(X)
        
        # 计算累积解释方差比
        cumsum_variance = np.cumsum(self.pca.explained_variance_ratio_)
        
        # 找到解释方差达到阈值所需的主成分数量
        n_components = np.argmax(cumsum_variance >= variance_threshold) + 1
        
        # 如果所有主成分都无法达到阈值，使用所有主成分
        if n_components == 0:
            n_components = len(cumsum_variance)
        
        # 只保留前n_components个主成分
        X_pca_reduced = X_pca[:, :n_components]
        
        # 创建降维后的DataFrame
        pc_columns = [f'PC{i+1}' for i in range(n_components)]
        pca_df = pd.DataFrame(X_pca_reduced, columns=pc_columns, index=feature_matrix.index)
        
        # 创建解释方差比DataFrame
        variance_df = pd.DataFrame({
            'component': [f'PC{i+1}' for i in range(len(cumsum_variance))],
            'explained_variance_ratio': self.pca.explained_variance_ratio_,
            'cumulative_variance_ratio': cumsum_variance,
        })
        
        return pca_df, variance_df
    
    def find_optimal_k(
        self,
        feature_matrix: pd.DataFrame,
        k_range: range = range(4, 11),
    ) -> int:
        """
        使用轮廓系数分析确定最优聚类数量K
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（可以是原始特征或PCA特征）
        k_range : range, default=range(4, 11)
            K值搜索范围
        
        Returns
        -------
        int
            最优K值
        """
        # 排除非数值列和event_id
        numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
        # 明确排除event_id
        if 'event_id' in numeric_cols:
            numeric_cols.remove('event_id')
        X = feature_matrix[numeric_cols].values
        
        if len(X) < max(k_range):
            # 如果样本数少于最大K值，使用样本数作为上限
            k_range = range(min(k_range), min(len(X), max(k_range)) + 1)
        
        best_k = min(k_range) if len(k_range) > 0 else 2
        best_score = -1
        
        scores = []
        
        for k in k_range:
            if k >= len(X):
                break
            
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                score = silhouette_score(X, labels)
                scores.append((k, score))
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception as e:
                print(f"警告: K={k} 聚类失败: {e}")
                continue
        
        print(f"轮廓系数分析结果:")
        for k, score in scores:
            print(f"  K={k}: {score:.4f}")
        print(f"最优K值: {best_k} (轮廓系数={best_score:.4f})")
        
        return best_k
    
    def cluster(
        self,
        feature_matrix: pd.DataFrame,
        n_clusters: Optional[int] = None,
        use_pca: bool = True,
        variance_threshold: float = 0.95,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        K-Means聚类
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            预处理后的特征矩阵
        n_clusters : Optional[int], default=None
            聚类数量，如果为None则自动确定
        use_pca : bool, default=True
            是否在PCA特征上进行聚类
        variance_threshold : float, default=0.95
            PCA解释方差阈值（当use_pca=True时使用）
        
        Returns
        -------
        Tuple[pd.DataFrame, np.ndarray]
            (带聚类标签的特征矩阵, 聚类标签数组)
        """
        # 如果使用PCA
        if use_pca:
            pca_features, variance_df = self.perform_pca(feature_matrix, variance_threshold)
            cluster_features = pca_features
            print(f"PCA降维完成: {len(variance_df)}个主成分，保留前{len(pca_features.columns)}个主成分")
            print(f"累积解释方差: {variance_df.iloc[len(pca_features.columns)-1]['cumulative_variance_ratio']:.4f}")
        else:
            numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id（不参与聚类）
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            cluster_features = feature_matrix[numeric_cols]
        
        # 自动确定K值（如果为None则使用默认值4）
        if n_clusters is None:
            n_clusters = 4  # 默认使用4个聚类
            print(f"使用默认聚类数量: {n_clusters}")
        
        # 执行K-Means聚类
        numeric_cols_cluster = cluster_features.select_dtypes(include=[np.number]).columns.tolist()
        # 再次确保排除event_id（虽然cluster_features应该已经排除了）
        if 'event_id' in numeric_cols_cluster:
            numeric_cols_cluster.remove('event_id')
        X = cluster_features[numeric_cols_cluster].values
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        # 将标签添加到特征矩阵
        result_df = feature_matrix.copy()
        result_df['cluster_label'] = labels
        
        return result_df, labels
    
    def visualize_pca(
        self,
        pca_features: pd.DataFrame,
        labels: np.ndarray,
        save_path: Optional[str] = None,
        use_3d: bool = True,
    ):
        """
        PCA可视化（三维或二维散点图）
        
        Parameters
        ----------
        pca_features : pd.DataFrame
            PCA降维后的特征矩阵
        labels : np.ndarray
            聚类标签
        save_path : Optional[str], default=None
            保存路径，如果为None则显示图形
        use_3d : bool, default=True
            是否使用三维可视化（PC1, PC2, PC3），False则使用二维（PC1, PC2）
        """
        if len(pca_features.columns) < 2:
            print("警告: PCA特征维度不足2，无法进行可视化")
            return
        
        if use_3d and len(pca_features.columns) < 3:
            print("警告: PCA特征维度不足3，将使用二维可视化")
            use_3d = False
        
        if use_3d:
            # 三维可视化
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # 提取PC1, PC2, PC3
            pc1 = pca_features.iloc[:, 0].values
            pc2 = pca_features.iloc[:, 1].values
            pc3 = pca_features.iloc[:, 2].values
            
            # 绘制三维散点图
            scatter = ax.scatter(
                pc1, pc2, pc3,
                c=labels,
                cmap='viridis',
                alpha=0.6,
                s=50,
                edgecolors='k',
                linewidths=0.5
            )
            
            ax.set_xlabel(f'{pca_features.columns[0]}', fontsize=12, fontweight='bold')
            ax.set_ylabel(f'{pca_features.columns[1]}', fontsize=12, fontweight='bold')
            ax.set_zlabel(f'{pca_features.columns[2]}', fontsize=12, fontweight='bold')
            ax.set_title('PCA 3D Visualization (PC1, PC2, PC3)', fontsize=14, fontweight='bold', pad=20)
            
            # 添加颜色条
            cbar = fig.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
            cbar.set_label('Cluster Label', fontsize=11)
            
            # 添加网格
            ax.grid(True, alpha=0.3)
            
            # 保存或显示图形
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"PCA可视化已保存至: {save_path}")
            else:
                plt.show()
            
            plt.close()
            
        else:
            # 二维可视化（向后兼容）
            plt.figure(figsize=(10, 8))
            
            # 提取PC1和PC2
            pc1 = pca_features.iloc[:, 0].values
            pc2 = pca_features.iloc[:, 1].values
            
            # 绘制散点图
            scatter = plt.scatter(pc1, pc2, c=labels, cmap='viridis', alpha=0.6, s=50)
            plt.colorbar(scatter, label='Cluster Label')
            plt.xlabel(f'{pca_features.columns[0]}', fontsize=12, fontweight='bold')
            plt.ylabel(f'{pca_features.columns[1]}', fontsize=12, fontweight='bold')
            plt.title('PCA Visualization (PC1 vs PC2)', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"PCA可视化已保存至: {save_path}")
            else:
                plt.show()
            
            plt.close()
    
    def compute_clustering_metrics(
        self,
        feature_matrix: pd.DataFrame,
        k_range: range = range(4, 11),
        use_pca: bool = False,
        variance_threshold: float = 0.95,
    ) -> Dict:
        """
        计算不同K值下的轮廓系数和Inertia
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（已预处理）
        k_range : range, default=range(4, 11)
            K值搜索范围
        use_pca : bool, default=False
            是否使用PCA降维后的特征
        variance_threshold : float, default=0.95
            PCA解释方差阈值（当use_pca=True时使用）
        
        Returns
        -------
        Dict
            包含轮廓系数和inertia的字典
        """
        # 准备特征
        if use_pca:
            if self.pca is None:
                pca_features, variance_df = self.perform_pca(feature_matrix, variance_threshold)
            else:
                numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
                # 明确排除event_id
                if 'event_id' in numeric_cols:
                    numeric_cols.remove('event_id')
                X = feature_matrix[numeric_cols].values
                X_pca = self.pca.transform(X)
                pca_features = pd.DataFrame(
                    X_pca,
                    columns=[f'PC{i+1}' for i in range(X_pca.shape[1])],
                    index=feature_matrix.index
                )
            cluster_features = pca_features
        else:
            numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            cluster_features = feature_matrix[numeric_cols]
        
        # 确定K值范围
        n_samples = len(cluster_features)
        k_max = min(max(k_range), n_samples - 1)
        k_min = max(min(k_range), 4)
        k_range_adjusted = range(k_min, k_max + 1)
        
        if k_max < k_min:
            raise ValueError(f"样本数 {n_samples} 太少，无法计算（至少需要 {k_min + 1} 个样本）")
        
        # 提取数值特征（cluster_features应该已经排除了event_id，但为了保险再检查一次）
        X = cluster_features.select_dtypes(include=[np.number]).values
        
        # 计算不同K值的轮廓系数和inertia
        scores = []
        best_k = k_min
        best_score = -1
        
        for k in k_range_adjusted:
            if k >= n_samples:
                break
            
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                score = silhouette_score(X, labels)
                inertia = kmeans.inertia_
                
                scores.append({
                    'k': int(k),
                    'silhouette_score': float(score),
                    'inertia': float(inertia),
                })
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception as e:
                print(f"警告: K={k} 聚类失败: {e}")
                continue
        
        return {
            'best_k': int(best_k),
            'best_score': float(best_score),
            'scores': scores,
            'n_samples': int(n_samples),
            'feature_dimension': len(cluster_features.columns),
            'use_pca': use_pca,
        }
    
    def plot_elbow_method(
        self,
        feature_matrix: pd.DataFrame,
        k_range: range = range(2, 10),
        use_pca: bool = False,
        variance_threshold: float = 0.95,
        save_path: Optional[str] = None,
    ) -> Dict:
        """
        绘制肘部法则图并返回inertia数据
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（已预处理）
        k_range : range, default=range(4, 11)
            K值搜索范围
        use_pca : bool, default=False
            是否使用PCA降维后的特征
        variance_threshold : float, default=0.95
            PCA解释方差阈值（当use_pca=True时使用）
        save_path : Optional[str], default=None
            保存路径，如果为None则显示图形
        
        Returns
        -------
        Dict
            包含inertia数据的字典
        """
        # 准备特征
        if use_pca:
            if self.pca is None:
                pca_features, variance_df = self.perform_pca(feature_matrix, variance_threshold)
            else:
                numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
                # 明确排除event_id
                if 'event_id' in numeric_cols:
                    numeric_cols.remove('event_id')
                X = feature_matrix[numeric_cols].values
                X_pca = self.pca.transform(X)
                pca_features = pd.DataFrame(
                    X_pca,
                    columns=[f'PC{i+1}' for i in range(X_pca.shape[1])],
                    index=feature_matrix.index
                )
            cluster_features = pca_features
        else:
            numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            cluster_features = feature_matrix[numeric_cols]
        
        # 确定K值范围
        n_samples = len(cluster_features)
        k_max = min(max(k_range), n_samples - 1)
        k_min = max(min(k_range), 2)  # 肘部法则从K=2开始
        k_range_adjusted = range(k_min, k_max + 1)
        
        if k_max < k_min:
            raise ValueError(f"样本数 {n_samples} 太少，无法计算（至少需要 {k_min + 1} 个样本）")
        
        # 提取数值特征（cluster_features应该已经排除了event_id，但为了保险再检查一次）
        X = cluster_features.select_dtypes(include=[np.number]).values
        
        # 计算不同K值的inertia
        k_values = []
        inertias = []
        
        for k in k_range_adjusted:
            if k >= n_samples:
                break
            
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X)
                inertia = kmeans.inertia_
                k_values.append(k)
                inertias.append(inertia)
            except Exception as e:
                print(f"警告: K={k} 聚类失败: {e}")
                continue
        
        if len(k_values) == 0:
            raise ValueError("没有成功计算任何K值的inertia")
        
        # 计算下降率和下降量
        inertia_data = []
        for i, (k, inertia) in enumerate(zip(k_values, inertias)):
            if i == 0:
                decrease = 0.0
                decrease_rate = 0.0
            else:
                prev_inertia = inertias[i-1]
                decrease = prev_inertia - inertia
                decrease_rate = (decrease / prev_inertia) * 100 if prev_inertia > 0 else 0
            
            inertia_data.append({
                'k': int(k),
                'inertia': float(inertia),
                'decrease': float(decrease),
                'decrease_rate': float(decrease_rate),
            })
        
        # 绘制肘部法则图
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Number of Clusters (K)', fontsize=12)
        plt.ylabel('Within-Cluster Sum of Squares (Inertia)', fontsize=12)
        plt.title('Elbow Method: Inertia vs Number of Clusters', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(k_values)
        
        # 添加数值标签
        for k, inertia in zip(k_values, inertias):
            plt.annotate(f'{inertia:.1f}', 
                        (k, inertia), 
                        textcoords="offset points", 
                        xytext=(0,10), 
                        ha='center',
                        fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"肘部法则图已保存至: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return {
            'inertia_data': inertia_data,
            'n_samples': int(n_samples),
            'feature_dimension': len(cluster_features.columns),
            'use_pca': use_pca,
        }
    
    def compute_and_plot_pca_loadings(
        self,
        feature_matrix: pd.DataFrame,
        variance_threshold: float = 0.95,
        n_components: Optional[int] = None,
        save_path: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        计算并可视化PCA载荷矩阵
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（已预处理）
        variance_threshold : float, default=0.95
            PCA解释方差阈值
        n_components : Optional[int], default=None
            要显示的主成分数量（默认：使用variance_threshold确定）
        save_path : Optional[str], default=None
            保存路径，如果为None则显示图形
        
        Returns
        -------
        Tuple[pd.DataFrame, Dict]
            (载荷矩阵DataFrame, 统计信息字典)
        """
        # 确保已执行PCA
        if self.pca is None:
            pca_features, variance_df = self.perform_pca(feature_matrix, variance_threshold)
        else:
            numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
            # 明确排除event_id
            if 'event_id' in numeric_cols:
                numeric_cols.remove('event_id')
            X = feature_matrix[numeric_cols].values
            X_pca = self.pca.transform(X)
            variance_df = pd.DataFrame({
                'component': [f'PC{i+1}' for i in range(len(self.pca.explained_variance_ratio_))],
                'explained_variance_ratio': self.pca.explained_variance_ratio_,
                'cumulative_variance_ratio': np.cumsum(self.pca.explained_variance_ratio_),
            })
            pca_features = pd.DataFrame(
                X_pca,
                columns=[f'PC{i+1}' for i in range(X_pca.shape[1])],
                index=feature_matrix.index
            )
        
        # 获取原始特征名称（排除event_id）
        numeric_cols = feature_matrix.select_dtypes(include=[np.number]).columns.tolist()
        # 明确排除event_id
        if 'event_id' in numeric_cols:
            numeric_cols.remove('event_id')
        original_feature_names = numeric_cols
        
        # 确定要显示的主成分数量
        if n_components is not None:
            n_components_to_show = min(n_components, len(pca_features.columns))
        else:
            n_components_to_show = len(pca_features.columns)
        
        # 获取PCA载荷矩阵
        pca_components = self.pca.components_[:n_components_to_show, :]
        explained_variance_ratios = self.pca.explained_variance_ratio_[:n_components_to_show]
        
        # 创建载荷矩阵DataFrame
        loadings_df = pd.DataFrame(
            pca_components,
            index=[f'PC{i+1}\n({explained_variance_ratios[i]:.1%})' for i in range(n_components_to_show)],
            columns=original_feature_names
        )
        
        # 绘制热力图
        n_features = len(original_feature_names)
        n_pcs = n_components_to_show
        
        fig_width = max(12, n_features * 0.4)
        fig_height = max(8, n_pcs * 0.6)
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # 计算颜色映射的范围（对称的）
        vmax = np.max(np.abs(loadings_df.values))
        vmin = -vmax
        
        # 绘制热力图
        im = ax.imshow(
            loadings_df.values,
            cmap='RdBu_r',
            aspect='auto',
            vmin=vmin,
            vmax=vmax,
            interpolation='nearest'
        )
        
        # 设置坐标轴标签
        ax.set_xticks(np.arange(len(loadings_df.columns)))
        ax.set_yticks(np.arange(len(loadings_df.index)))
        ax.set_xticklabels(loadings_df.columns, rotation=45, ha='right')
        ax.set_yticklabels(loadings_df.index)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Loading', fontsize=11)
        
        # 添加网格线
        ax.set_xticks(np.arange(len(loadings_df.columns)) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(loadings_df.index)) + 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
        
        ax.set_xlabel('Original Features', fontsize=12, fontweight='bold')
        ax.set_ylabel('Principal Components (Explained Variance Ratio)', fontsize=12, fontweight='bold')
        ax.set_title('PCA Loadings Matrix: Principal Components vs Original Features', 
                     fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PCA载荷矩阵热力图已保存至: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        # 构建统计信息
        stats_data = {
            'n_original_features': len(original_feature_names),
            'n_components': n_components_to_show,
            'n_components_total': len(self.pca.explained_variance_ratio_),
            'pca_variance_threshold': float(variance_threshold),
            'cumulative_variance_ratio': float(
                variance_df.iloc[n_components_to_show - 1]['cumulative_variance_ratio']
            ),
            'explained_variance_ratios': [float(v) for v in explained_variance_ratios],
            'feature_names': original_feature_names,
            'loadings_summary': {
                f'PC{i+1}': {
                    'explained_variance_ratio': float(explained_variance_ratios[i]),
                    'max_loading_feature': original_feature_names[np.argmax(np.abs(pca_components[i, :]))],
                    'max_loading_value': float(np.max(np.abs(pca_components[i, :]))),
                }
                for i in range(n_components_to_show)
            }
        }
        
        return loadings_df, stats_data


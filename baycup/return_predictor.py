"""收益预测模型模块"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional, Any
from pathlib import Path
import joblib
import json

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


class ReturnPredictor:
    """收益预测器（预测事件第四天到窗口结束的平均日收益率）"""
    
    # 用于预测的特征列表（18个早期特征，F1-F18）
    PREDICTION_FEATURES = [
        'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10',
        'F11', 'F12', 'F13', 'F14', 'F15', 'F16', 'F17', 'F18'
    ]
    
    # 聚类调整系数（根据建模设计第十八节）
    CLUSTER_ADJUSTMENT_FACTORS = {
        0: 1.2,  # 聚类0（共识事件）：收益预期较高
        1: 0.8,  # 聚类1（炒作事件）：收益预期保守
        2: 1.1,  # 聚类2（宏观事件）：中等预期
    }
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        初始化收益预测器
        
        Parameters
        ----------
        model_type : str, default='xgboost'
            模型类型：'xgboost' 或 'lightgbm'
        """
        if model_type not in ['xgboost', 'lightgbm']:
            raise ValueError(f"不支持的模型类型: {model_type}，应为 'xgboost' 或 'lightgbm'")
        
        if model_type == 'xgboost' and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost未安装，请使用 pip install xgboost 安装")
        
        if model_type == 'lightgbm' and not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM未安装，请使用 pip install lightgbm 安装")
        
        self.model_type = model_type
        self.model = None
        self.best_params_ = None
    
    def prepare_training_data(
        self,
        feature_matrix: pd.DataFrame,
        portfolio_returns_dict: Dict[int, pd.Series],
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（包含所有事件，F1到F18）
        portfolio_returns_dict : Dict[int, pd.Series]
            事件组合收益率字典，键为事件ID，值为组合收益率Series
            用于计算目标变量：事件第四天（t₀+3）到窗口结束的平均日收益率
        
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            (特征矩阵, 目标变量)
        """
        # 提取用于预测的特征（18个早期特征）
        available_features = [f for f in self.PREDICTION_FEATURES if f in feature_matrix.columns]
        if len(available_features) < len(self.PREDICTION_FEATURES):
            missing = set(self.PREDICTION_FEATURES) - set(available_features)
            print(f"警告: 缺少特征: {missing}")
        
        X = feature_matrix[available_features].copy()
        
        # 计算目标变量：事件第四天（t₀+3）到窗口结束的平均日收益率
        # 计算公式：mean(R_{p,t}) for t ∈ [t₀+3, t_end]
        y_values = []
        event_ids = []
        
        for event_id in X.index:
            if event_id in portfolio_returns_dict:
                portfolio_returns = portfolio_returns_dict[event_id]
                
                # 确保是Series类型
                if not isinstance(portfolio_returns, pd.Series):
                    print(f"警告: 事件 {event_id} 的组合收益率不是Series类型，跳过")
                    continue
                
                # 检查数据长度：至少需要4天（前3天观察期 + 第4天开始交易）
                if len(portfolio_returns) < 4:
                    print(f"警告: 事件 {event_id} 的组合收益率数据不足4天（实际: {len(portfolio_returns)}天），跳过")
                    continue
                
                # 提取从索引3（t₀+3）到末尾的数据
                # 注意：索引0是t₀，索引1是t₀+1，索引2是t₀+2，索引3是t₀+3
                returns_from_day4 = portfolio_returns.iloc[3:]
                
                # 移除NaN值
                returns_from_day4 = returns_from_day4.dropna()
                
                if len(returns_from_day4) == 0:
                    print(f"警告: 事件 {event_id} 从第4天开始的有效收益率数据为空，跳过")
                    continue
                
                # 计算平均日收益率
                mean_return = float(np.mean(returns_from_day4))
                y_values.append(mean_return)
                event_ids.append(event_id)
            else:
                print(f"警告: 事件 {event_id} 不在portfolio_returns_dict中，跳过")
        
        # 过滤特征矩阵
        X = X.loc[event_ids]
        y = pd.Series(y_values, index=event_ids, name='mean_return_from_day4')
        
        return X, y
    
    def train_predictor(
        self,
        feature_matrix: pd.DataFrame,
        portfolio_returns_dict: Dict[int, pd.Series],
        cv: int = 5,
        n_jobs: int = -1,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        训练收益预测器
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（包含所有训练事件，F1到F18）
        portfolio_returns_dict : Dict[int, pd.Series]
            事件组合收益率字典，用于计算目标变量
        cv : int, default=5
            交叉验证折数
        n_jobs : int, default=-1
            并行任务数
        
        Returns
        -------
        Tuple[Any, Dict[str, Any]]
            (训练好的回归器, 评估指标字典)
        """
        # 准备训练数据
        X, y = self.prepare_training_data(feature_matrix, portfolio_returns_dict)
        
        if len(X) == 0:
            raise ValueError("没有可用的训练数据")
        
        print(f"训练数据: {len(X)} 个事件")
        print(f"目标变量统计: 均值={y.mean():.6f}, 标准差={y.std():.6f}, 最小值={y.min():.6f}, 最大值={y.max():.6f}")
        
        # 根据建模设计第十八节要求，不使用GridSearchCV，直接使用默认超参数
        if self.model_type == 'xgboost':
            base_model = xgb.XGBRegressor(
                random_state=42,
                eval_metric='rmse',
            )
        else:  # lightgbm
            base_model = lgb.LGBMRegressor(
                random_state=42,
                verbose=-1,
            )
        
        # 直接使用默认超参数训练
        print(f"训练 {self.model_type} 模型（使用默认超参数）...")
        self.model = base_model
        self.model.fit(X.values, y.values)
        self.best_params_ = {}
        
        # 评估模型
        y_pred = self.model.predict(X.values)
        
        # 计算评估指标
        metrics = {
            'r2': float(r2_score(y.values, y_pred)),
            'mae': float(mean_absolute_error(y.values, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y.values, y_pred))),
        }
        
        # 交叉验证评估
        print("进行交叉验证评估...")
        cv_scores = cross_val_score(self.model, X.values, y.values, cv=cv, scoring='r2', n_jobs=n_jobs)
        metrics['cv_r2_mean'] = float(cv_scores.mean())
        metrics['cv_r2_std'] = float(cv_scores.std())
        
        print(f"模型评估指标: R²={metrics['r2']:.4f}, MAE={metrics['mae']:.6f}, RMSE={metrics['rmse']:.6f}")
        print(f"交叉验证 R²: {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")
        
        return self.model, metrics
    
    def predict(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        """
        预测事件的平均日收益率（从第四天到窗口结束）
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（F1到F18），至少包含PREDICTION_FEATURES中的特征
        
        Returns
        -------
        np.ndarray
            预测的平均日收益率
        """
        if self.model is None:
            raise ValueError("模型未训练或未加载，无法预测")
        
        # 提取用于预测的特征
        available_features = [f for f in self.PREDICTION_FEATURES if f in feature_matrix.columns]
        if len(available_features) < len(self.PREDICTION_FEATURES):
            missing = set(self.PREDICTION_FEATURES) - set(available_features)
            raise ValueError(f"缺少必需特征: {missing}")
        
        X = feature_matrix[available_features]
        return self.model.predict(X.values)
    
    def adjust_by_cluster(
        self,
        predicted_return: float,
        cluster_label: int,
    ) -> float:
        """
        根据聚类类别调整预测收益率
        
        Parameters
        ----------
        predicted_return : float
            基础预测收益率
        cluster_label : int
            聚类标签（0, 1, 2）
        
        Returns
        -------
        float
            调整后的预期收益率
        """
        if cluster_label not in self.CLUSTER_ADJUSTMENT_FACTORS:
            print(f"警告: 未知的聚类标签 {cluster_label}，使用默认系数1.0")
            return predicted_return
        
        adjustment_factor = self.CLUSTER_ADJUSTMENT_FACTORS[cluster_label]
        adjusted_return = predicted_return * adjustment_factor
        
        return adjusted_return
    
    def save_model(self, filepath: str):
        """保存模型到文件"""
        if self.model is None:
            raise ValueError("模型未训练，无法保存")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, filepath)
        print(f"模型已保存至: {filepath}")
    
    def load_model(self, filepath: str):
        """从文件加载模型"""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        self.model = joblib.load(filepath)
        print(f"模型已加载: {filepath}")
    
    def save_metrics(self, metrics: Dict[str, Any], filepath: str):
        """保存评估指标到JSON文件"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        
        print(f"评估指标已保存至: {filepath}")


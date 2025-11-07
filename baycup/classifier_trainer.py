"""监督分类模型训练模块"""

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
    print("警告: XGBoost未安装，将无法使用XGBoost模型")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("警告: LightGBM未安装，将无法使用LightGBM模型")

from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


class ClassifierTrainer:
    """监督分类模型训练器"""
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        初始化分类器训练器
        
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
        self.feature_names_ = None
    
    def train_classifier(
        self,
        feature_matrix: pd.DataFrame,
        cluster_labels: pd.Series,
        use_grid_search: bool = False,  # 默认不使用网格搜索（回退到无超参数调优版本）
        cv: int = 5,
        n_jobs: int = -1,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        训练分类器
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（N×18），每行一个事件，每列一个特征（F1到F18）
        cluster_labels : pd.Series
            聚类标签（N×1），值为0, 1, 2
        use_grid_search : bool, default=False
            是否使用网格搜索进行超参数优化（已回退，默认False）
            注意：保留此参数以便未来可能恢复超参数调优功能
        cv : int, default=5
            交叉验证折数
        n_jobs : int, default=-1
            并行任务数
        
        Returns
        -------
        Tuple[Any, Dict[str, Any]]
            (训练好的分类器, 评估指标字典)
        """
        # 准备数据
        X = feature_matrix.values
        y = cluster_labels.values
        
        # 保存特征名称
        self.feature_names_ = feature_matrix.columns.tolist()
        
        # 检查数据
        if len(X) != len(y):
            raise ValueError(f"特征矩阵和标签长度不匹配: {len(X)} vs {len(y)}")
        
        if len(X) == 0:
            raise ValueError("特征矩阵为空")
        
        # 根据建模设计第十八节要求，回退到无超参数调优版本
        # 直接使用默认超参数训练模型
        # 注意：以下代码保留了GridSearchCV的结构，但默认不使用，以便未来可能恢复
        if self.model_type == 'xgboost':
            # 定义超参数网格（已注释，保留以便未来恢复）
            # param_grid = {
            #     'n_estimators': [50, 100, 150],
            #     'max_depth': [3, 4, 5],
            #     'learning_rate': [0.05, 0.1, 0.15],
            #     'subsample': [0.8, 0.9],
            #     'colsample_bytree': [0.8, 0.9],
            #     'reg_alpha': [0.1, 0.5],
            #     'reg_lambda': [1.0, 2.0],
            # }
            base_model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=3,
                random_state=42,
                eval_metric='mlogloss',
            )
        else:  # lightgbm
            # 定义超参数网格（已注释，保留以便未来恢复）
            # param_grid = {
            #     'n_estimators': [50, 100, 150],
            #     'max_depth': [3, 4, 5],
            #     'learning_rate': [0.05, 0.1, 0.15],
            #     'subsample': [0.8, 0.9],
            #     'colsample_bytree': [0.8, 0.9],
            #     'reg_alpha': [0.1, 0.5],
            #     'reg_lambda': [1.0, 2.0],
            # }
            base_model = lgb.LGBMClassifier(
                objective='multiclass',
                num_class=3,
                random_state=42,
                verbose=-1,
            )
        
        # 直接使用默认超参数训练（回退到无超参数调优版本）
        # 注意：以下GridSearchCV代码已注释，保留以便未来可能恢复
        if use_grid_search:
            # 未来如需恢复超参数调优，可取消注释以下代码
            # print(f"使用网格搜索优化 {self.model_type} 超参数...")
            # grid_search = GridSearchCV(
            #     base_model,
            #     param_grid,
            #     cv=cv,
            #     scoring='accuracy',
            #     n_jobs=n_jobs,
            #     verbose=1,
            # )
            # grid_search.fit(X, y)
            # self.model = grid_search.best_estimator_
            # self.best_params_ = grid_search.best_params_
            # print(f"最佳超参数: {self.best_params_}")
            print(f"警告: 网格搜索功能已禁用，使用默认超参数训练模型")
            print(f"训练 {self.model_type} 模型（使用默认超参数）...")
            self.model = base_model
            self.model.fit(X, y)
            self.best_params_ = {}
        else:
            print(f"训练 {self.model_type} 模型（使用默认超参数）...")
            self.model = base_model
            self.model.fit(X, y)
            self.best_params_ = {}
        
        # 评估模型
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)
        
        # 计算评估指标
        metrics = {
            'accuracy': float(accuracy_score(y, y_pred)),
            'precision_macro': float(precision_score(y, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y, y_pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y, y_pred, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
            'classification_report': classification_report(y, y_pred, output_dict=True),
        }
        
        # 交叉验证评估
        print("进行交叉验证评估...")
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy', n_jobs=n_jobs)
        metrics['cv_accuracy_mean'] = float(cv_scores.mean())
        metrics['cv_accuracy_std'] = float(cv_scores.std())
        
        # 特征重要性
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = dict(zip(self.feature_names_, self.model.feature_importances_.tolist()))
            # 按重要性排序
            feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
            metrics['feature_importance'] = feature_importance
        
        return self.model, metrics
    
    def save_model(self, filepath: str):
        """
        保存模型到文件
        
        Parameters
        ----------
        filepath : str
            保存路径（.pkl或.joblib格式）
        """
        if self.model is None:
            raise ValueError("模型未训练，无法保存")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, filepath)
        print(f"模型已保存至: {filepath}")
    
    def load_model(self, filepath: str):
        """
        从文件加载模型
        
        Parameters
        ----------
        filepath : str
            模型文件路径
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        self.model = joblib.load(filepath)
        print(f"模型已加载: {filepath}")
    
    def predict(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        """
        预测聚类标签
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（N×18）
        
        Returns
        -------
        np.ndarray
            预测的聚类标签（N×1）
        """
        if self.model is None:
            raise ValueError("模型未训练或未加载，无法预测")
        
        X = feature_matrix.values
        return self.model.predict(X)
    
    def predict_proba(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        """
        预测聚类标签的概率
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            特征矩阵（N×18）
        
        Returns
        -------
        np.ndarray
            预测的概率矩阵（N×3），每行对应一个事件，每列对应一个聚类（0, 1, 2）
        """
        if self.model is None:
            raise ValueError("模型未训练或未加载，无法预测")
        
        X = feature_matrix.values
        return self.model.predict_proba(X)
    
    def save_metrics(self, metrics: Dict[str, Any], filepath: str):
        """
        保存评估指标到JSON文件
        
        Parameters
        ----------
        metrics : Dict[str, Any]
            评估指标字典
        filepath : str
            保存路径
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # 转换numpy类型为Python原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
        
        serializable_metrics = convert_to_serializable(metrics)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_metrics, f, ensure_ascii=False, indent=2)
        
        print(f"评估指标已保存至: {filepath}")


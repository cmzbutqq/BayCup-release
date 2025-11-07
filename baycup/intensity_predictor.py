"""Event_Intensity预测器模块"""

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

from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


class IntensityPredictor:
    """Event_Intensity预测器（针对簇0事件）"""
    
    # 用于预测的特征列表（根据建模文档第749行）
    PREDICTION_FEATURES = ['F1', 'F2', 'F3', 'F4', 'F6', 'F7', 'F9', 'F10', 'F14', 'F15']
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        初始化强度预测器
        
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
        event_features_dict: Dict[int, pd.DataFrame],
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（包含所有事件，F1到F18）
        event_features_dict : Dict[int, pd.DataFrame]
            事件特征字典，键为事件ID，值为事件分析结果DataFrame
            用于计算目标变量：mean(I_E(t))
        
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            (特征矩阵, 目标变量)
        """
        # 提取用于预测的特征
        available_features = [f for f in self.PREDICTION_FEATURES if f in feature_matrix.columns]
        if len(available_features) < len(self.PREDICTION_FEATURES):
            missing = set(self.PREDICTION_FEATURES) - set(available_features)
            print(f"警告: 缺少特征: {missing}")
        
        X = feature_matrix[available_features].copy()
        
        # 计算目标变量：mean(I_E(t))（事件窗口期内所有日期的平均强度）
        y_values = []
        event_ids = []
        
        for event_id in X.index:
            if event_id in event_features_dict:
                event_df = event_features_dict[event_id]
                if 'intensity' in event_df.columns:
                    mean_intensity = event_df['intensity'].mean()
                    y_values.append(mean_intensity)
                    event_ids.append(event_id)
                else:
                    print(f"警告: 事件 {event_id} 缺少intensity列，跳过")
            else:
                print(f"警告: 事件 {event_id} 不在event_features_dict中，跳过")
        
        # 过滤特征矩阵
        X = X.loc[event_ids]
        y = pd.Series(y_values, index=event_ids, name='mean_intensity')
        
        return X, y
    
    def train_predictor(
        self,
        feature_matrix: pd.DataFrame,
        event_features_dict: Dict[int, pd.DataFrame],
        use_grid_search: bool = False,  # 默认不使用网格搜索（回退到无超参数调优版本）
        cv: int = 5,
        n_jobs: int = -1,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        训练强度预测器
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（包含所有簇0事件，F1到F18）
        event_features_dict : Dict[int, pd.DataFrame]
            事件特征字典，用于计算目标变量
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
            (训练好的回归器, 评估指标字典)
        """
        # 准备训练数据
        X, y = self.prepare_training_data(feature_matrix, event_features_dict)
        
        if len(X) == 0:
            raise ValueError("没有可用的训练数据")
        
        print(f"训练数据: {len(X)} 个事件")
        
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
            base_model = xgb.XGBRegressor(
                random_state=42,
                eval_metric='rmse',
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
            base_model = lgb.LGBMRegressor(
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
            #     scoring='r2',
            #     n_jobs=n_jobs,
            #     verbose=1,
            # )
            # grid_search.fit(X.values, y.values)
            # self.model = grid_search.best_estimator_
            # self.best_params_ = grid_search.best_params_
            # print(f"最佳超参数: {self.best_params_}")
            print(f"警告: 网格搜索功能已禁用，使用默认超参数训练模型")
            print(f"训练 {self.model_type} 模型（使用默认超参数）...")
            self.model = base_model
            self.model.fit(X.values, y.values)
            self.best_params_ = {}
        else:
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
        
        return self.model, metrics
    
    def predict(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        """
        预测Event_Intensity
        
        Parameters
        ----------
        feature_matrix : pd.DataFrame
            早期特征矩阵（F1到F18），至少包含PREDICTION_FEATURES中的特征
        
        Returns
        -------
        np.ndarray
            预测的平均强度值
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


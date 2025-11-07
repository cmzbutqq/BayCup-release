"""第三问主分析器模块"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np

from .data_loader import DataLoader
from .panel_data_builder import PanelDataBuilder
from .early_feature_extractor import EarlyFeatureExtractor
from .classifier_trainer import ClassifierTrainer
from .intensity_predictor import IntensityPredictor
from .return_predictor import ReturnPredictor
from .garch_parameter_loader import GARCHParameterLoader
from .volatility_forecaster import VolatilityForecaster
from .strategy_optimizer import StrategyOptimizer
from .backtester import Backtester
from .grid_backtester import GridBacktester
from .event_analyzer import EventAnalyzer


class ThirdRoundAnalyzer:
    """第三问主分析器"""
    
    def __init__(
        self,
        data_loader: Optional[DataLoader] = None,
        panel_builder: Optional[PanelDataBuilder] = None,
    ):
        """
        初始化第三问分析器
        
        Parameters
        ----------
        data_loader : Optional[DataLoader]
            数据加载器
        panel_builder : Optional[PanelDataBuilder]
            面板数据构建器
        """
        self.data_loader = data_loader or DataLoader()
        self.panel_builder = panel_builder or PanelDataBuilder(data_loader=self.data_loader)
        self.garch_loader = GARCHParameterLoader()
    
    def _load_test_events(
        self,
        events_summary_path: str,
    ) -> List[Tuple[int, str, str, List[str], str]]:
        """
        从events_summary.csv加载测试集事件
        
        测试集条件：filtered=True 且 filter_reason 包含 'B_E(1)=' 且 B_E(1) >= 6 且 B_E(1) < 10
        
        注意：对于被过滤的事件（filtered=True），events_summary.csv中的max_breadth字段
        实际存储的是初始广度B_E(1)，而不是最大广度。这是为了保持与历史数据的兼容性。
        
        Parameters
        ----------
        events_summary_path : str
            events_summary.csv文件路径
        
        Returns
        -------
        List[Tuple[int, str, str, List[str], str]]
            测试集事件列表，每个元素为 (event_id, start_date, end_date, stock_codes, description)
        """
        summary_path = Path(events_summary_path)
        if not summary_path.exists():
            print(f"警告: events_summary.csv不存在: {events_summary_path}")
            return []
        
        summary_df = pd.read_csv(summary_path, encoding='utf-8-sig')
        
        # 筛选测试集事件
        test_events = []
        for _, row in summary_df.iterrows():
            # 检查过滤条件
            if not row.get('filtered', False):
                continue
            
            filter_reason = str(row.get('filter_reason', ''))
            if 'B_E(1)=' not in filter_reason:
                continue
            
            # 从filter_reason中提取B_E(1)值（更可靠的方法）
            match = re.search(r'B_E\(1\)=([\d.]+)', filter_reason)
            if match:
                B_E_1 = float(match.group(1))
            else:
                # 回退方案：使用max_breadth字段（对于被过滤的事件，它存储的是B_E(1)）
                max_breadth = row.get('max_breadth')
                if pd.isna(max_breadth):
                    continue
                B_E_1 = float(max_breadth)
            
            # 测试集条件：6 <= B_E(1) < 10
            if B_E_1 < 6 or B_E_1 >= 10:
                continue
            
            # 获取事件信息
            event_id = int(row['event_id'])
            event_start_date = str(row['event_start_date'])
            event_estimated_end_date = str(row.get('event_estimated_end_date', event_start_date))
            event_description = str(row.get('event_description', ''))
            
            # 从events.json获取股票代码
            events_json_path = Path("events.json")
            if events_json_path.exists():
                events_list = self.panel_builder.load_events_from_json(str(events_json_path))
                for eid, start, end, stocks, desc in events_list:
                    if eid == event_id:
                        test_events.append((event_id, start, end, stocks, desc))
                        break
            else:
                # 如果没有events.json，使用默认值
                test_events.append((event_id, event_start_date, event_estimated_end_date, [], event_description))
        
        print(f"从events_summary.csv加载了 {len(test_events)} 个测试集事件（B_E(1) >= 6 且 < 10）")
        if len(test_events) > 0:
            # 验证：显示前几个事件的B_E(1)值
            print(f"  示例事件ID: {[eid for eid, _, _, _, _ in test_events[:5]]}")
        return test_events
    
    def _filter_events_by_breadth(
        self,
        events_list: List[Tuple[int, str, str, List[str], str]],
        events_dir: str,
        min_breadth: float = 6.0,
        max_breadth: float = 10.0,
    ) -> List[Tuple[int, str, str, List[str], str]]:
        """
        根据B_E(1)筛选事件
        
        Parameters
        ----------
        events_list : List[Tuple[int, str, str, List[str], str]]
            事件列表
        events_dir : str
            事件结果目录路径
        min_breadth : float, default=6.0
            最小广度
        max_breadth : float, default=10.0
            最大广度（不包含）
        
        Returns
        -------
        List[Tuple[int, str, str, List[str], str]]
            筛选后的事件列表
        """
        filtered_events = []
        events_dict = self.panel_builder.load_event_features_from_csv(events_dir=events_dir)
        
        for event_id, start_date, end_date, stock_codes, description in events_list:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            if 'breadth' not in event_df.columns or len(event_df) == 0:
                continue
            
            B_E_1 = float(event_df.iloc[0]['breadth']) if not pd.isna(event_df.iloc[0]['breadth']) else 0.0
            
            if min_breadth <= B_E_1 < max_breadth:
                filtered_events.append((event_id, start_date, end_date, stock_codes, description))
        
        return filtered_events
    
    def train_models(
        self,
        events_dir: str,
        clustering_results_path: str,
        output_dir: str = "output/third_round/models",
        model_type: str = 'xgboost',
        use_grid_search: bool = False,  # 默认不使用网格搜索（回退到无超参数调优版本）
        events_summary_path: Optional[str] = None,
    ):
        """
        训练分类器和强度预测器
        
        Parameters
        ----------
        events_dir : str
            事件结果目录路径
        clustering_results_path : str
            聚类结果CSV文件路径
        output_dir : str
            输出目录
        model_type : str, default='xgboost'
            模型类型：'xgboost' 或 'lightgbm'
        use_grid_search : bool, default=False
            是否使用网格搜索（已回退，默认False）
            注意：根据建模设计第十八节要求，已回退到无超参数调优版本
        events_summary_path : Optional[str], default=None
            events_summary.csv文件路径（用于加载测试集事件）
            如果提供，将加载测试集事件（B_E(1) >= 6 且 < 10）
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 加载聚类结果
        clustering_df = self.panel_builder.load_clustering_results(clustering_results_path)
        print(f"加载了 {len(clustering_df)} 个事件的聚类结果")
        
        # 2. 加载事件特征
        event_ids = clustering_df['event_id'].tolist()
        events_dict = self.panel_builder.load_event_features_from_csv(
            events_dir=events_dir,
            event_ids=event_ids,
        )
        print(f"加载了 {len(events_dict)} 个事件的特征数据")
        
        # 3. 加载事件信息（从events.json）
        events_json_path = Path("events.json")
        events_list = []  # 初始化events_list，以便后续使用
        if events_json_path.exists():
            events_list = self.panel_builder.load_events_from_json(str(events_json_path))
            events_info = {
                event_id: {
                    'event_start_date': start_date,
                    'stock_codes': stock_codes,
                }
                for event_id, start_date, end_date, stock_codes, description in events_list
                if event_id in event_ids
            }
        else:
            print("警告: events.json不存在，将使用默认事件信息")
            events_info = {}
        
        # 4. 提取早期特征
        print("提取早期特征...")
        feature_extractor = EarlyFeatureExtractor(data_loader=self.data_loader)
        
        all_features = []
        valid_event_ids = []
        
        for event_id in event_ids:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            event_info = events_info.get(event_id, {})
            event_start_date = event_info.get('event_start_date')
            stock_codes = event_info.get('stock_codes')
            
            if event_start_date is None:
                # 尝试从事件数据中推断
                if 'date' in event_df.columns:
                    event_start_date = str(event_df['date'].iloc[0].date())
                else:
                    print(f"警告: 事件 {event_id} 缺少开始日期，跳过")
                    continue
            
            try:
                features = feature_extractor.extract_early_features(
                    event_result_df=event_df,
                    event_start_date=event_start_date,
                    stock_codes=stock_codes,
                )
                all_features.append(features)
                valid_event_ids.append(event_id)
            except Exception as e:
                print(f"警告: 提取事件 {event_id} 的特征失败: {e}")
                continue
        
        feature_matrix = pd.DataFrame(all_features, index=valid_event_ids)
        feature_matrix.index.name = 'event_id'
        print(f"成功提取 {len(feature_matrix)} 个事件的早期特征")
        
        # 5. 数据集划分：训练集=聚类结果中的所有事件（97个），测试集=从events_summary.csv筛选
        print("\n数据集划分：")
        print("  训练集：聚类结果中的所有事件（事件集内的事件）")
        train_event_ids = valid_event_ids
        print(f"  训练集事件数: {len(train_event_ids)}")
        
        # 加载测试集事件（如果提供了events_summary_path）
        test_event_ids = []
        if events_summary_path:
            test_events_list = self._load_test_events(events_summary_path)
            test_event_ids = [eid for eid, _, _, _, _ in test_events_list]
            print(f"  测试集事件数: {len(test_event_ids)}（B_E(1) >= 6 且 < 10）")
        else:
            print("  测试集：未提供events_summary_path，跳过测试集加载")
        
        # 6. 获取聚类标签
        cluster_labels = clustering_df.set_index('event_id').loc[valid_event_ids, 'cluster_label']
        
        # 7. 训练分类器
        print("训练分类器...")
        classifier_trainer = ClassifierTrainer(model_type=model_type)
        classifier, classifier_metrics = classifier_trainer.train_classifier(
            feature_matrix=feature_matrix,
            cluster_labels=cluster_labels,
            use_grid_search=use_grid_search,
        )
        
        # 保存分类器
        classifier_path = output_path / f'classifier_{model_type}.pkl'
        classifier_trainer.save_model(str(classifier_path))
        classifier_trainer.save_metrics(classifier_metrics, str(output_path / f'classifier_metrics_{model_type}.json'))
        
        # 如果有测试集，评估模型在测试集上的表现
        if events_summary_path and len(test_event_ids) > 0:
            print("\n评估模型在测试集上的表现...")
            # 加载测试集事件数据
            test_events_list = self._load_test_events(events_summary_path)
            test_events_dict = {eid: (start, end, stocks, desc) for eid, start, end, stocks, desc in test_events_list}
            
            # 从 output/test_events 加载测试集事件数据
            test_events_dir = "output/test_events"
            test_events_data_dict = self.panel_builder.load_event_features_from_csv(
                events_dir=test_events_dir,
                event_ids=test_event_ids,
            )
            print(f"从 {test_events_dir} 加载了 {len(test_events_data_dict)} 个测试集事件的数据")
            
            # 重新提取测试集的特征
            test_features = []
            test_valid_ids = []
            for event_id in test_event_ids:
                # 优先从 test_events_data_dict 加载，如果没有则从 events_dict 加载
                if event_id in test_events_data_dict:
                    event_df = test_events_data_dict[event_id]
                elif event_id in events_dict:
                    event_df = events_dict[event_id]
                else:
                    print(f"警告: 测试集事件 {event_id} 的数据不存在，跳过")
                    continue
                if event_id in test_events_dict:
                    event_start_date, event_end_date, stock_codes, description = test_events_dict[event_id]
                else:
                    # 从events_info获取
                    event_info = events_info.get(event_id, {})
                    event_start_date = event_info.get('event_start_date')
                    stock_codes = event_info.get('stock_codes')
                    if event_start_date is None:
                        if 'date' in event_df.columns:
                            event_start_date = str(event_df['date'].iloc[0].date())
                        else:
                            continue
                
                try:
                    features = feature_extractor.extract_early_features(
                        event_result_df=event_df,
                        event_start_date=event_start_date,
                        stock_codes=stock_codes,
                    )
                    test_features.append(features)
                    test_valid_ids.append(event_id)
                except Exception as e:
                    print(f"警告: 提取测试集事件 {event_id} 的特征失败: {e}")
                    continue
            
            if len(test_features) > 0:
                test_feature_matrix = pd.DataFrame(test_features, index=test_valid_ids)
                # 注意：测试集事件可能不在聚类结果中，所以不能直接获取cluster_label
                # 这里只评估预测，不评估准确率（因为测试集没有真实的聚类标签）
                test_predictions = classifier_trainer.model.predict(test_feature_matrix.values)
                
                print(f"测试集事件数: {len(test_valid_ids)}")
                print(f"测试集预测完成（预测结果: {np.bincount(test_predictions.astype(int))}）")
                
                # 保存测试集评估结果
                test_metrics = {
                    'test_size': len(test_valid_ids),
                    'train_size': len(train_event_ids),
                    'test_predictions': test_predictions.tolist(),
                    'test_event_ids': test_valid_ids,
                }
                with open(output_path / f'test_metrics_{model_type}.json', 'w', encoding='utf-8') as f:
                    json.dump(test_metrics, f, indent=2, ensure_ascii=False)
            else:
                print("⚠️  警告: 无法提取测试集特征，跳过测试集评估")
        
        # 8. 训练强度预测器（簇0）
        print("训练Event_Intensity预测器（簇0）...")
        cluster_0_event_ids = cluster_labels[cluster_labels == 0].index.tolist()
        
        if len(cluster_0_event_ids) > 0:
            cluster_0_features = feature_matrix.loc[cluster_0_event_ids]
            cluster_0_events_dict = {eid: events_dict[eid] for eid in cluster_0_event_ids if eid in events_dict}
            
            intensity_predictor_trainer = IntensityPredictor(model_type=model_type)
            intensity_predictor, intensity_metrics = intensity_predictor_trainer.train_predictor(
                feature_matrix=cluster_0_features,
                event_features_dict=cluster_0_events_dict,
                use_grid_search=use_grid_search,
            )
            
            # 保存强度预测器
            intensity_path = output_path / f'intensity_predictor_{model_type}.pkl'
            intensity_predictor_trainer.save_model(str(intensity_path))
            intensity_predictor_trainer.save_metrics(intensity_metrics, str(output_path / f'intensity_metrics_{model_type}.json'))
        else:
            print("警告: 没有簇0事件，跳过强度预测器训练")
        
        # 9. 训练收益预测模型（根据建模设计第十八节）
        print("\n训练收益预测模型...")
        print("  目标变量：事件第四天（t₀+3）到窗口结束的平均日收益率")
        print("  特征：18个早期特征（F1-F18）")
        
        # 为训练集事件构建组合收益率字典
        portfolio_returns_dict = {}
        for event_id in train_event_ids:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            event_info = events_info.get(event_id, {})
            event_start_date = event_info.get('event_start_date')
            stock_codes = event_info.get('stock_codes')
            
            if event_start_date is None:
                if 'date' in event_df.columns:
                    event_start_date = str(event_df['date'].iloc[0].date())
                else:
                    continue
            
            if stock_codes is None or len(stock_codes) == 0:
                continue
            
            try:
                # 获取事件的实际日期范围
                if 'date' in event_df.columns:
                    event_dates = pd.to_datetime(event_df['date'])
                    actual_start_date = event_dates.min().strftime('%Y-%m-%d')
                    actual_end_date = event_dates.max().strftime('%Y-%m-%d')
                else:
                    actual_start_date = event_start_date
                    # 如果没有date列，使用事件定义的结束日期
                    # 从events_list中查找
                    actual_end_date = None
                    for eid, start, end, _, _ in events_list:
                        if eid == event_id:
                            actual_end_date = end
                            break
                    if actual_end_date is None:
                        continue
                
                # 构建真实的等权重组合收益率
                portfolio_df = self.panel_builder.build_portfolio_returns_for_event(
                    event_id=event_id,
                    stock_codes=stock_codes,
                    start_date=actual_start_date,
                    end_date=actual_end_date,
                    portfolio_type='equal_weight',
                )
                
                if portfolio_df.empty:
                    continue
                
                # 将DataFrame转换为Series，以date为索引
                portfolio_df['date'] = pd.to_datetime(portfolio_df['date'])
                portfolio_returns = portfolio_df.set_index('date')['portfolio_return']
                
                # 确保日期索引是datetime类型
                portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
                
                # 移除NaN值
                portfolio_returns = portfolio_returns.dropna()
                
                # 确保至少有一些有效数据（至少需要4天：前3天观察期 + 第4天开始交易）
                if len(portfolio_returns) >= 4:
                    portfolio_returns_dict[event_id] = portfolio_returns
            except Exception as e:
                print(f"警告: 事件 {event_id} 构建组合收益率失败: {e}")
                continue
        
        print(f"成功构建 {len(portfolio_returns_dict)} 个事件的组合收益率数据")
        
        if len(portfolio_returns_dict) > 0:
            # 训练收益预测模型
            return_predictor_trainer = ReturnPredictor(model_type=model_type)
            return_predictor, return_metrics = return_predictor_trainer.train_predictor(
                feature_matrix=feature_matrix,
                portfolio_returns_dict=portfolio_returns_dict,
            )
            
            # 保存收益预测模型
            return_path = output_path / f'return_predictor_{model_type}.pkl'
            return_predictor_trainer.save_model(str(return_path))
            return_predictor_trainer.save_metrics(return_metrics, str(output_path / f'return_metrics_{model_type}.json'))
            print(f"收益预测模型已保存至: {return_path}")
        else:
            print("警告: 没有可用的组合收益率数据，跳过收益预测模型训练")
        
        print(f"\n模型训练完成，结果保存在: {output_path}")
    
    def run_backtest(
        self,
        events_json_path: str,
        events_dir: str,
        clustering_results_path: str,
        models_dir: str,
        output_dir: str = "output/third_round/backtest",
    ):
        """
        执行回测
        
        Parameters
        ----------
        events_json_path : str
            events.json文件路径
        events_dir : str
            事件结果目录路径
        clustering_results_path : str
            聚类结果CSV文件路径
        models_dir : str
            模型文件目录
        output_dir : str
            输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 加载模型
        models_path = Path(models_dir)
        classifier_trainer = ClassifierTrainer()
        classifier_trainer.load_model(str(models_path / 'classifier_xgboost.pkl'))
        
        intensity_predictor_trainer = IntensityPredictor()
        intensity_predictor_path = models_path / 'intensity_predictor_xgboost.pkl'
        if intensity_predictor_path.exists():
            intensity_predictor_trainer.load_model(str(intensity_predictor_path))
            intensity_predictor = intensity_predictor_trainer
        else:
            intensity_predictor = None
        
        # 2. 加载GARCH参数
        garch_params = self.garch_loader.load_parameters()
        
        # 3. 初始化组件
        volatility_forecaster = VolatilityForecaster(garch_params=garch_params)
        strategy_optimizer = StrategyOptimizer()
        
        backtester = Backtester(
            classifier=classifier_trainer.model,
            intensity_predictor=intensity_predictor.model if intensity_predictor else None,
            volatility_forecaster=volatility_forecaster,
            strategy_optimizer=strategy_optimizer,
            garch_params=garch_params,
        )
        
        # 4. 加载事件数据
        events_list_raw = self.panel_builder.load_events_from_json(events_json_path)
        
        clustering_df = self.panel_builder.load_clustering_results(clustering_results_path)
        events_dict = self.panel_builder.load_event_features_from_csv(events_dir=events_dir)
        
        # 5. 准备回测数据
        events_list = []
        feature_extractor = EarlyFeatureExtractor(data_loader=self.data_loader)
        
        for event_id, event_start_date, event_end_date, stock_codes, description in events_list_raw:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            
            # 提取早期特征
            try:
                early_features = feature_extractor.extract_early_features(
                    event_result_df=event_df,
                    event_start_date=event_start_date,
                    stock_codes=stock_codes,
                )
            except Exception as e:
                print(f"警告: 提取事件 {event_id} 的特征失败: {e}")
                continue
            
            # 构建组合收益率序列
            # 使用真实的等权重组合收益率，而不是intensity代理
            try:
                # 获取事件的实际日期范围（从event_df中获取）
                if 'date' in event_df.columns:
                    event_dates = pd.to_datetime(event_df['date'])
                    actual_start_date = event_dates.min().strftime('%Y-%m-%d')
                    actual_end_date = event_dates.max().strftime('%Y-%m-%d')
                else:
                    # 如果没有date列，使用事件定义的日期范围
                    actual_start_date = event_start_date
                    actual_end_date = event_end_date
                
                # 构建真实的等权重组合收益率
                portfolio_df = self.panel_builder.build_portfolio_returns_for_event(
                    event_id=event_id,
                    stock_codes=stock_codes,
                    start_date=actual_start_date,
                    end_date=actual_end_date,
                    portfolio_type='equal_weight',
                )
                
                if portfolio_df.empty:
                    print(f"警告: 事件 {event_id} 的组合收益率数据为空，跳过")
                    continue
                
                # 将DataFrame转换为Series，以date为索引
                portfolio_df['date'] = pd.to_datetime(portfolio_df['date'])
                portfolio_returns = portfolio_df.set_index('date')['portfolio_return']
                
                # 确保日期索引是datetime类型
                portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
                
                # 移除NaN值
                portfolio_returns = portfolio_returns.dropna()
                
                # 确保至少有一些有效数据
                if len(portfolio_returns) < 3:
                    print(f"警告: 事件 {event_id} 的有效收益率数据不足3天（实际: {len(portfolio_returns)}天），跳过")
                    continue
                    
            except Exception as e:
                print(f"警告: 事件 {event_id} 构建组合收益率失败: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # 获取初始广度
            initial_breadth = event_df.iloc[0]['breadth'] if 'breadth' in event_df.columns else None
            
            events_list.append({
                'event_result_df': event_df,
                'portfolio_returns': portfolio_returns,
                'early_features': early_features,
                'event_start_date': event_start_date,
                'stock_codes': stock_codes,
                'initial_breadth': initial_breadth,
            })
        
        # 6. 执行回测
        print(f"开始回测 {len(events_list)} 个事件...")
        summary_df = backtester.backtest_multiple_events(events_list, output_dir=str(output_path))
        
        # 7. 计算汇总指标
        if len(summary_df) > 0:
            summary_stats = {
                'total_events': len(summary_df),
                'avg_return': float(summary_df['total_return'].mean()),
                'total_return': float(summary_df['total_return'].sum()),
                'avg_sharpe_ratio': float(summary_df['sharpe_ratio'].mean()),
                'avg_max_drawdown': float(summary_df['max_drawdown'].mean()),
                'avg_win_rate': float(summary_df['win_rate'].mean()),
                'total_trades': int(summary_df['num_trades'].sum()),
                'total_transaction_cost': float(summary_df['total_transaction_cost'].sum()),
            }
            
            with open(output_path / 'backtest_summary_stats.json', 'w', encoding='utf-8') as f:
                json.dump(summary_stats, f, ensure_ascii=False, indent=2)
            
            print(f"回测完成，结果保存在: {output_path}")
            print(f"汇总统计: {summary_stats}")
        
        return summary_df
    
    def run_backtest_with_return_prediction(
        self,
        events_json_path: str,
        events_dir: str,
        clustering_results_path: str,
        models_dir: str,
        output_dir: str = "output/third_round/backtest_with_return_prediction",
        events_summary_path: Optional[str] = None,
    ):
        """
        使用收益预测模型执行回测（新策略）
        
        根据建模设计第十八节，使用收益预测模型替代简单的符号判断方法。
        
        Parameters
        ----------
        events_json_path : str
            events.json文件路径
        events_dir : str
            事件结果目录路径
        clustering_results_path : str
            聚类结果CSV文件路径
        models_dir : str
            模型文件目录
        output_dir : str
            输出目录
        events_summary_path : Optional[str], default=None
            events_summary.csv文件路径（用于区分训练集和测试集）
        
        Returns
        -------
        Dict[str, pd.DataFrame]
            包含训练集和测试集回测结果的字典
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 加载模型
        models_path = Path(models_dir)
        classifier_trainer = ClassifierTrainer()
        classifier_trainer.load_model(str(models_path / 'classifier_xgboost.pkl'))
        
        intensity_predictor_trainer = IntensityPredictor()
        intensity_predictor_path = models_path / 'intensity_predictor_xgboost.pkl'
        if intensity_predictor_path.exists():
            intensity_predictor_trainer.load_model(str(intensity_predictor_path))
            intensity_predictor = intensity_predictor_trainer
        else:
            intensity_predictor = None
        
        # 加载收益预测模型
        return_predictor_trainer = ReturnPredictor()
        return_predictor_path = models_path / 'return_predictor_xgboost.pkl'
        if not return_predictor_path.exists():
            raise FileNotFoundError(f"收益预测模型不存在: {return_predictor_path}，请先训练模型")
        return_predictor_trainer.load_model(str(return_predictor_path))
        print(f"已加载收益预测模型: {return_predictor_path}")
        
        # 2. 加载GARCH参数
        garch_params = self.garch_loader.load_parameters()
        
        # 3. 初始化组件（使用新策略）
        volatility_forecaster = VolatilityForecaster(garch_params=garch_params)
        # 显式设置交易成本为0.05%（0.0005）
        strategy_optimizer = StrategyOptimizer(transaction_cost=0.0005)
        
        backtester = Backtester(
            classifier=classifier_trainer.model,
            intensity_predictor=intensity_predictor.model if intensity_predictor else None,
            volatility_forecaster=volatility_forecaster,
            strategy_optimizer=strategy_optimizer,
            garch_params=garch_params,
            return_predictor=return_predictor_trainer,  # 设置收益预测模型
            use_predicted_return=True,  # 使用新策略
            transaction_cost=0.0005,  # 显式设置交易成本为0.05%
        )
        
        # 4. 加载事件数据
        events_list_raw = self.panel_builder.load_events_from_json(events_json_path)
        clustering_df = self.panel_builder.load_clustering_results(clustering_results_path)
        events_dict = self.panel_builder.load_event_features_from_csv(events_dir=events_dir)
        
        # 5. 区分训练集和测试集
        train_event_ids = clustering_df['event_id'].tolist()
        test_event_ids = []
        if events_summary_path:
            test_events_list = self._load_test_events(events_summary_path)
            test_event_ids = [eid for eid, _, _, _, _ in test_events_list]
            
            # 加载测试集事件数据（如果测试集事件数据在单独的目录中）
            if len(test_event_ids) > 0:
                test_events_dir = Path("output/test_events")
                if test_events_dir.exists():
                    print(f"从 {test_events_dir} 加载测试集事件数据...")
                    test_events_dict = self.panel_builder.load_event_features_from_csv(
                        events_dir=str(test_events_dir),
                        event_ids=test_event_ids,
                    )
                    # 合并测试集事件数据到主事件字典
                    events_dict.update(test_events_dict)
                    print(f"已加载 {len(test_events_dict)} 个测试集事件的数据")
                else:
                    print(f"警告: 测试集事件数据目录不存在: {test_events_dir}")
                    print(f"提示: 运行 --generate-test-events 来生成测试集事件数据")
        
        # 6. 准备回测数据
        events_list = []
        feature_extractor = EarlyFeatureExtractor(data_loader=self.data_loader)
        
        for event_id, event_start_date, event_end_date, stock_codes, description in events_list_raw:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            
            # 提取早期特征
            try:
                early_features = feature_extractor.extract_early_features(
                    event_result_df=event_df,
                    event_start_date=event_start_date,
                    stock_codes=stock_codes,
                )
            except Exception as e:
                print(f"警告: 提取事件 {event_id} 的特征失败: {e}")
                continue
            
            # 构建组合收益率序列
            try:
                if 'date' in event_df.columns:
                    event_dates = pd.to_datetime(event_df['date'])
                    actual_start_date = event_dates.min().strftime('%Y-%m-%d')
                    actual_end_date = event_dates.max().strftime('%Y-%m-%d')
                else:
                    actual_start_date = event_start_date
                    actual_end_date = event_end_date
                
                portfolio_df = self.panel_builder.build_portfolio_returns_for_event(
                    event_id=event_id,
                    stock_codes=stock_codes,
                    start_date=actual_start_date,
                    end_date=actual_end_date,
                    portfolio_type='equal_weight',
                )
                
                if portfolio_df.empty:
                    print(f"警告: 事件 {event_id} 的组合收益率数据为空，跳过")
                    continue
                
                portfolio_df['date'] = pd.to_datetime(portfolio_df['date'])
                portfolio_returns = portfolio_df.set_index('date')['portfolio_return']
                portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
                portfolio_returns = portfolio_returns.dropna()
                
                if len(portfolio_returns) < 3:
                    print(f"警告: 事件 {event_id} 的有效收益率数据不足3天（实际: {len(portfolio_returns)}天），跳过")
                    continue
                    
            except Exception as e:
                print(f"警告: 事件 {event_id} 构建组合收益率失败: {e}")
                continue
            
            # 获取初始广度
            initial_breadth = event_df.iloc[0]['breadth'] if 'breadth' in event_df.columns else None
            
            events_list.append({
                'event_result_df': event_df,
                'portfolio_returns': portfolio_returns,
                'early_features': early_features,
                'event_start_date': event_start_date,
                'stock_codes': stock_codes,
                'initial_breadth': initial_breadth,
                'event_id': event_id,  # 添加event_id以便区分训练集和测试集
            })
        
        # 7. 分别对训练集和测试集执行回测
        results = {}
        
        # 训练集回测
        train_events = [e for e in events_list if e['event_id'] in train_event_ids]
        if len(train_events) > 0:
            print(f"\n开始训练集回测（{len(train_events)} 个事件）...")
            train_output_path = output_path / 'train'
            train_output_path.mkdir(parents=True, exist_ok=True)
            # 移除 event_id 字段，因为 backtest_event 不接受这个参数
            train_events_clean = [{k: v for k, v in e.items() if k != 'event_id'} for e in train_events]
            train_summary_df = backtester.backtest_multiple_events(train_events_clean, output_dir=str(train_output_path))
            results['train'] = train_summary_df
            
            if len(train_summary_df) > 0:
                train_stats = {
                    'total_events': len(train_summary_df),
                    'avg_return': float(train_summary_df['total_return'].mean()),
                    'total_return': float(train_summary_df['total_return'].sum()),
                    'avg_sharpe_ratio': float(train_summary_df['sharpe_ratio'].mean()),
                    'avg_max_drawdown': float(train_summary_df['max_drawdown'].mean()),
                    'avg_win_rate': float(train_summary_df['win_rate'].mean()),
                    'total_trades': int(train_summary_df['num_trades'].sum()),
                    'total_transaction_cost': float(train_summary_df['total_transaction_cost'].sum()),
                }
                with open(train_output_path / 'backtest_summary_stats.json', 'w', encoding='utf-8') as f:
                    json.dump(train_stats, f, ensure_ascii=False, indent=2)
                print(f"训练集回测完成，结果保存在: {train_output_path}")
                print(f"训练集汇总统计: {train_stats}")
        
        # 测试集回测
        if len(test_event_ids) > 0:
            test_events = [e for e in events_list if e['event_id'] in test_event_ids]
            if len(test_events) > 0:
                print(f"\n开始测试集回测（{len(test_events)} 个事件）...")
                test_output_path = output_path / 'test'
                test_output_path.mkdir(parents=True, exist_ok=True)
                # 移除 event_id 字段，因为 backtest_event 不接受这个参数
                test_events_clean = [{k: v for k, v in e.items() if k != 'event_id'} for e in test_events]
                test_summary_df = backtester.backtest_multiple_events(test_events_clean, output_dir=str(test_output_path))
                results['test'] = test_summary_df
                
                if len(test_summary_df) > 0:
                    test_stats = {
                        'total_events': len(test_summary_df),
                        'avg_return': float(test_summary_df['total_return'].mean()),
                        'total_return': float(test_summary_df['total_return'].sum()),
                        'avg_sharpe_ratio': float(test_summary_df['sharpe_ratio'].mean()),
                        'avg_max_drawdown': float(test_summary_df['max_drawdown'].mean()),
                        'avg_win_rate': float(test_summary_df['win_rate'].mean()),
                        'total_trades': int(test_summary_df['num_trades'].sum()),
                        'total_transaction_cost': float(test_summary_df['total_transaction_cost'].sum()),
                    }
                    with open(test_output_path / 'backtest_summary_stats.json', 'w', encoding='utf-8') as f:
                        json.dump(test_stats, f, ensure_ascii=False, indent=2)
                    print(f"测试集回测完成，结果保存在: {test_output_path}")
                    print(f"测试集汇总统计: {test_stats}")
        
        print(f"\n新策略回测完成，结果保存在: {output_path}")
        return results
    
    def prepare_events_for_backtest(
        self,
        events_list_raw: List[Tuple[int, str, str, List[str], str]],
        events_dir: str,
    ) -> List[Dict[str, Any]]:
        """
        为回测准备事件数据
        
        Parameters
        ----------
        events_list_raw : List[Tuple[int, str, str, List[str], str]]
            原始事件列表
        events_dir : str
            事件结果目录路径
        
        Returns
        -------
        List[Dict[str, Any]]
            准备好的事件列表，每个事件包含回测所需的所有数据
        """
        events_dict = self.panel_builder.load_event_features_from_csv(events_dir=events_dir)
        events_list = []
        feature_extractor = EarlyFeatureExtractor(data_loader=self.data_loader)
        
        for event_id, event_start_date, event_end_date, stock_codes, description in events_list_raw:
            if event_id not in events_dict:
                continue
            
            event_df = events_dict[event_id]
            
            # 提取早期特征
            try:
                early_features = feature_extractor.extract_early_features(
                    event_result_df=event_df,
                    event_start_date=event_start_date,
                    stock_codes=stock_codes,
                )
            except Exception as e:
                print(f"警告: 提取事件 {event_id} 的特征失败: {e}")
                continue
            
            # 构建组合收益率序列
            # 使用真实的等权重组合收益率，而不是intensity代理
            try:
                # 获取事件的实际日期范围（从event_df中获取）
                if 'date' in event_df.columns:
                    event_dates = pd.to_datetime(event_df['date'])
                    actual_start_date = event_dates.min().strftime('%Y-%m-%d')
                    actual_end_date = event_dates.max().strftime('%Y-%m-%d')
                else:
                    # 如果没有date列，使用事件定义的日期范围
                    actual_start_date = event_start_date
                    actual_end_date = event_end_date
                
                # 构建真实的等权重组合收益率
                portfolio_df = self.panel_builder.build_portfolio_returns_for_event(
                    event_id=event_id,
                    stock_codes=stock_codes,
                    start_date=actual_start_date,
                    end_date=actual_end_date,
                    portfolio_type='equal_weight',
                )
                
                if portfolio_df.empty:
                    print(f"警告: 事件 {event_id} 的组合收益率数据为空，跳过")
                    continue
                
                # 将DataFrame转换为Series，以date为索引
                portfolio_df['date'] = pd.to_datetime(portfolio_df['date'])
                portfolio_returns = portfolio_df.set_index('date')['portfolio_return']
                
                # 确保日期索引是datetime类型
                portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
                
                # 移除NaN值
                portfolio_returns = portfolio_returns.dropna()
                
                # 确保至少有一些有效数据
                if len(portfolio_returns) < 3:
                    print(f"警告: 事件 {event_id} 的有效收益率数据不足3天（实际: {len(portfolio_returns)}天），跳过")
                    continue
                    
            except Exception as e:
                print(f"警告: 事件 {event_id} 构建组合收益率失败: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # 获取初始广度
            initial_breadth = event_df.iloc[0]['breadth'] if 'breadth' in event_df.columns else None
            
            events_list.append({
                'event_result_df': event_df,
                'portfolio_returns': portfolio_returns,
                'early_features': early_features,
                'event_start_date': event_start_date,
                'stock_codes': stock_codes,
                'initial_breadth': initial_breadth,
            })
        
        return events_list
    
    def run_grid_backtest(
        self,
        events_json_path: str,
        events_dir: str,
        clustering_results_path: str,
        models_dir: str,
        output_dir: str = "output/third_round/grid_backtest",
        events_summary_path: Optional[str] = None,
    ):
        """
        执行网格化回测（分别对训练集和测试集）
        
        Parameters
        ----------
        events_json_path : str
            events.json文件路径
        events_dir : str
            事件结果目录路径
        clustering_results_path : str
            聚类结果CSV文件路径
        models_dir : str
            模型文件目录
        output_dir : str
            输出目录
        events_summary_path : Optional[str]
            events_summary.csv文件路径（用于加载测试集）
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 加载模型
        models_path = Path(models_dir)
        classifier_trainer = ClassifierTrainer()
        classifier_trainer.load_model(str(models_path / 'classifier_xgboost.pkl'))
        
        intensity_predictor_trainer = IntensityPredictor()
        intensity_predictor_path = models_path / 'intensity_predictor_xgboost.pkl'
        if intensity_predictor_path.exists():
            intensity_predictor_trainer.load_model(str(intensity_predictor_path))
            intensity_predictor = intensity_predictor_trainer
        else:
            intensity_predictor = None
        
        # 2. 加载GARCH参数
        garch_params = self.garch_loader.load_parameters()
        
        # 3. 初始化波动率预测器
        volatility_forecaster = VolatilityForecaster(garch_params=garch_params)
        
        # 4. 准备训练集事件（从聚类结果中获取）
        print("\n准备训练集事件...")
        clustering_df = self.panel_builder.load_clustering_results(clustering_results_path)
        train_event_ids = clustering_df['event_id'].tolist()
        
        events_list_raw = self.panel_builder.load_events_from_json(events_json_path)
        train_events_raw = [(eid, start, end, stocks, desc) for eid, start, end, stocks, desc in events_list_raw if eid in train_event_ids]
        
        train_events_list = self.prepare_events_for_backtest(train_events_raw, events_dir)
        print(f"训练集事件数: {len(train_events_list)}")
        
        # 5. 准备测试集事件（如果提供了events_summary_path）
        test_events_list = []
        if events_summary_path:
            print("\n准备测试集事件...")
            # 首先尝试从 output/test_events 加载
            test_events_dir = "output/test_events"
            test_events_path = Path(test_events_dir)
            
            if test_events_path.exists():
                # 从 test_events 目录加载
                test_events_dict = self.panel_builder.load_event_features_from_csv(events_dir=test_events_dir)
                test_events_raw = self._load_test_events(events_summary_path)
                test_event_ids = [eid for eid, _, _, _, _ in test_events_raw]
                
                # 只保留有数据的事件
                test_events_raw_filtered = [
                    (eid, start, end, stocks, desc) 
                    for eid, start, end, stocks, desc in test_events_raw 
                    if eid in test_events_dict
                ]
                
                if len(test_events_raw_filtered) > 0:
                    test_events_list = self.prepare_events_for_backtest(test_events_raw_filtered, test_events_dir)
                    print(f"从 {test_events_dir} 加载了 {len(test_events_list)} 个测试集事件")
                else:
                    print(f"警告: {test_events_dir} 中没有找到测试集事件数据")
            else:
                print(f"警告: {test_events_dir} 目录不存在，测试集事件可能没有数据")
                print(f"提示: 运行 --generate-test-events 来生成测试集事件数据")
        
        # 6. 创建网格化回测器
        grid_backtester = GridBacktester(
            classifier=classifier_trainer.model,
            intensity_predictor=intensity_predictor.model if intensity_predictor else None,
            volatility_forecaster=volatility_forecaster,
            garch_params=garch_params,
        )
        
        # 7. 对训练集进行网格化回测
        print("\n" + "=" * 80)
        print("训练集网格化回测")
        print("=" * 80)
        train_grid_df = grid_backtester.run_grid_backtest(
            events_list=train_events_list,
        )
        
        if len(train_grid_df) > 0:
            grid_backtester.save_grid_results(
                grid_df=train_grid_df,
                output_dir=str(output_path / 'train'),
                dataset_name='train',
            )
        
        # 8. 对测试集进行网格化回测（如果有）
        if len(test_events_list) > 0:
            print("\n" + "=" * 80)
            print("测试集网格化回测")
            print("=" * 80)
            test_grid_df = grid_backtester.run_grid_backtest(
                events_list=test_events_list,
            )
            
            if len(test_grid_df) > 0:
                grid_backtester.save_grid_results(
                    grid_df=test_grid_df,
                    output_dir=str(output_path / 'test'),
                    dataset_name='test',
                )
        
        print("\n" + "=" * 80)
        print("网格化回测完成！")
        print("=" * 80)
        print(f"结果保存在: {output_path}")
    
    def generate_test_events(
        self,
        events_summary_path: str,
        events_json_path: str,
        output_dir: str = "output/test_events",
        estimation_window: int = 252,
        initial_window_length: int = 30,
        stability_test_window: int = 30,
        factor_type: str = "circulating",
        sigma_min: float = 0.005,
        sigma_min_cross: float = 0.001,
        B_min: int = 5,
    ):
        """
        重新分析测试集事件并保存到指定目录
        
        Parameters
        ----------
        events_summary_path : str
            events_summary.csv文件路径
        events_json_path : str
            events.json文件路径
        output_dir : str
            输出目录（默认：output/test_events）
        estimation_window : int
            三因子模型估计窗口长度（交易日）
        initial_window_length : int
            初始预测终点相对起点的长度L（交易日）
        stability_test_window : int
            平稳性检验滑动窗口长度（交易日）
        factor_type : str
            三因子类型："circulating" 或 "total"
        sigma_min : float
            最小噪音水平
        sigma_min_cross : float
            截面最小标准差
        B_min : int
            有效信号窗口最小样本数
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. 加载测试集事件
        print("=" * 80)
        print("生成测试集事件数据")
        print("=" * 80)
        test_events_list = self._load_test_events(events_summary_path)
        
        if len(test_events_list) == 0:
            print("警告: 没有找到测试集事件")
            return
        
        print(f"\n找到 {len(test_events_list)} 个测试集事件，开始重新分析...")
        
        # 2. 创建事件分析器
        event_analyzer = EventAnalyzer()
        
        # 3. 分析每个测试集事件
        success_count = 0
        for event_id, event_start_date, event_end_date, stock_codes, description in test_events_list:
            print(f"\n分析事件 {event_id}...")
            print(f"  开始日期: {event_start_date}")
            print(f"  结束日期: {event_end_date}")
            print(f"  股票数量: {len(stock_codes)}")
            
            try:
                # 执行分析（不进行过滤）
                result = event_analyzer.calculate_event_intensity_breadth(
                    stock_codes=stock_codes,
                    event_start_date=event_start_date,
                    event_estimated_end_date=event_end_date,
                    estimation_window=estimation_window,
                    initial_window_length=initial_window_length,
                    stability_test_window=stability_test_window,
                    factor_type=factor_type,
                    sigma_min=sigma_min,
                    sigma_min_cross=sigma_min_cross,
                    B_min=B_min,
                )
                
                if result.empty:
                    print(f"  警告: 事件 {event_id} 分析结果为空，跳过")
                    continue
                
                # 添加事件信息
                result['event_id'] = event_id
                result['event_start_date'] = event_start_date
                result['event_estimated_end_date'] = event_end_date
                result['stock_count'] = len(stock_codes)
                result['event_description'] = description
                
                # 保存结果
                event_output_file = output_path / f"event_{event_id:02d}_{event_start_date.replace('-', '')}.csv"
                result.to_csv(event_output_file, index=False, encoding='utf-8-sig')
                print(f"  ✓ 结果已保存至: {event_output_file}")
                success_count += 1
                
            except Exception as e:
                print(f"  ✗ 事件 {event_id} 分析失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "=" * 80)
        print(f"测试集事件生成完成！")
        print("=" * 80)
        print(f"成功分析: {success_count}/{len(test_events_list)} 个事件")
        print(f"结果保存在: {output_path}")


def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="第三问：事件驱动型投资策略分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 完整流程（训练模型 + 回测）
  uv run python -m baycup.third_round_analyzer --action all

  # 仅训练模型
  uv run python -m baycup.third_round_analyzer --action train

  # 仅执行回测（需要先有训练好的模型）
  uv run python -m baycup.third_round_analyzer --action backtest
        """,
    )
    
    parser.add_argument(
        "--action",
        type=str,
        default="all",
        choices=["all", "train", "backtest"],
        help="执行的操作：all（训练+回测）、train（仅训练）、backtest（仅回测），默认：all",
    )
    
    parser.add_argument(
        "--events-json",
        type=str,
        default="events.json",
        help="事件JSON文件路径（默认：events.json）",
    )
    
    parser.add_argument(
        "--events-dir",
        type=str,
        default="output/events",
        help="事件结果目录路径（默认：output/events）",
    )
    
    parser.add_argument(
        "--clustering-results",
        type=str,
        default="output/second_round/clustering_results.csv",
        help="聚类结果CSV文件路径（默认：output/second_round/clustering_results.csv）",
    )
    
    parser.add_argument(
        "--models-dir",
        type=str,
        default="output/third_round/models",
        help="模型文件目录（默认：output/third_round/models）",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/third_round",
        help="输出目录（默认：output/third_round）",
    )
    
    parser.add_argument(
        "--model-type",
        type=str,
        default="xgboost",
        choices=["xgboost", "lightgbm"],
        help="模型类型：xgboost 或 lightgbm（默认：xgboost）",
    )
    
    parser.add_argument(
        "--use-grid-search",
        action="store_true",
        default=False,  # 默认不使用网格搜索，符合建模.md第十八节要求（回退到无超参数调优版本）
        help="启用网格搜索进行超参数优化（默认：False，使用默认超参数，符合建模设计第十八节）",
    )
    
    parser.add_argument(
        "--no-skip-train-if-exists",
        action="store_true",
        default=False,
        help="如果模型已存在也强制重新训练（默认：如果模型已存在则跳过训练）",
    )
    
    parser.add_argument(
        "--events-summary",
        type=str,
        default="output/events/events_summary.csv",  # 默认路径，符合建模补充修改.md要求
        help="events_summary.csv文件路径（用于加载测试集事件，B_E(1) >= 6 且 < 10），默认：output/events/events_summary.csv",
    )
    
    parser.add_argument(
        "--grid-backtest",
        action="store_true",
        default=False,
        help="启用网格化回测模式（对训练集和测试集分别进行12种参数组合的回测）",
    )
    
    parser.add_argument(
        "--generate-test-events",
        action="store_true",
        default=False,
        help="重新分析测试集事件并保存到output/test_events目录",
    )
    
    parser.add_argument(
        "--use-original-strategy",
        action="store_true",
        default=False,
        help="使用原策略（简单符号判断方法）进行回测。默认：使用新策略（收益预测模型，符合建模.md第十八节）",
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("第三问：事件驱动型投资策略分析")
    print("=" * 80)
    
    # 创建分析器
    analyzer = ThirdRoundAnalyzer()
    
    # 生成测试集事件（如果需要）
    if args.generate_test_events:
        # 检查events_summary文件是否存在
        if not args.events_summary or not Path(args.events_summary).exists():
            print(f"\n错误: events_summary.csv文件不存在: {args.events_summary}")
            print("提示: 请先运行批量事件分析生成events_summary.csv文件")
            return 1
        
        try:
            analyzer.generate_test_events(
                events_summary_path=args.events_summary,
                events_json_path=args.events_json,
                output_dir="output/test_events",
            )
            print("\n测试集事件生成完成！")
        except Exception as e:
            print(f"\n错误: 生成测试集事件失败: {e}")
            import traceback
            traceback.print_exc()
            return 1
        
        # 如果只是生成测试集事件，直接返回
        if args.action not in ["all", "train", "backtest"]:
            return 0
    
    # 执行训练
    if args.action in ["all", "train"]:
        print("\n" + "=" * 80)
        print("步骤1: 训练模型")
        print("=" * 80)
        
        models_path = Path(args.models_dir)
        
        # 检查模型是否已存在
        classifier_path = models_path / f'classifier_{args.model_type}.pkl'
        if not args.no_skip_train_if_exists and classifier_path.exists():
            print(f"模型已存在: {classifier_path}")
            print("跳过训练（使用 --no-skip-train-if-exists 强制重新训练）")
        else:
            try:
                # 检查events_summary文件是否存在，如果不存在则设为None
                events_summary_path = args.events_summary
                if events_summary_path and not Path(events_summary_path).exists():
                    print(f"警告: events_summary.csv文件不存在: {events_summary_path}，将跳过测试集加载")
                    events_summary_path = None
                
                analyzer.train_models(
                    events_dir=args.events_dir,
                    clustering_results_path=args.clustering_results,
                    output_dir=args.models_dir,
                    model_type=args.model_type,
                    use_grid_search=args.use_grid_search,  # 默认False，符合建模.md第十八节要求
                    events_summary_path=events_summary_path,
                )
                print("\n模型训练完成！")
            except Exception as e:
                print(f"\n错误: 模型训练失败: {e}")
                import traceback
                traceback.print_exc()
                return 1
    
    # 执行回测
    if args.action in ["all", "backtest"]:
        print("\n" + "=" * 80)
        print("步骤2: 执行回测")
        print("=" * 80)
        
        try:
            # 根据参数决定使用哪个策略
            # 默认使用新策略（符合建模.md第十八节），除非明确指定使用原策略
            use_new_strategy = not args.use_original_strategy
            
            if use_new_strategy:
                # 使用收益预测模型的新策略回测（默认策略，符合建模.md第十八节）
                print("\n使用收益预测模型进行回测（新策略，默认）...")
                # 检查events_summary文件是否存在
                events_summary_path = args.events_summary
                if events_summary_path and not Path(events_summary_path).exists():
                    print(f"警告: events_summary.csv文件不存在: {events_summary_path}，将只回测训练集")
                    events_summary_path = None
                
                results = analyzer.run_backtest_with_return_prediction(
                    events_json_path=args.events_json,
                    events_dir=args.events_dir,
                    clustering_results_path=args.clustering_results,
                    models_dir=args.models_dir,
                    output_dir=args.output_dir + "/backtest_with_return_prediction",
                    events_summary_path=events_summary_path,
                )
                
                print("\n" + "=" * 80)
                print("新策略回测完成！")
                print("=" * 80)
                print(f"\n新策略回测结果已保存在: {args.output_dir}/backtest_with_return_prediction")
                if 'train' in results and len(results['train']) > 0:
                    train_df = results['train']
                    print(f"\n训练集回测汇总:")
                    print(f"  总事件数: {len(train_df)}")
                    print(f"  平均收益率: {train_df['total_return'].mean():.4f}")
                    print(f"  平均夏普比率: {train_df['sharpe_ratio'].mean():.4f}")
                    print(f"  平均最大回撤: {train_df['max_drawdown'].mean():.4f}")
                    print(f"  平均胜率: {train_df['win_rate'].mean():.4f}")
                if 'test' in results and len(results['test']) > 0:
                    test_df = results['test']
                    print(f"\n测试集回测汇总:")
                    print(f"  总事件数: {len(test_df)}")
                    print(f"  平均收益率: {test_df['total_return'].mean():.4f}")
                    print(f"  平均夏普比率: {test_df['sharpe_ratio'].mean():.4f}")
                    print(f"  平均最大回撤: {test_df['max_drawdown'].mean():.4f}")
                    print(f"  平均胜率: {test_df['win_rate'].mean():.4f}")
            elif args.grid_backtest:
                # 网格化回测模式（符合建模补充修改.md要求）
                # 检查events_summary文件是否存在
                events_summary_path = args.events_summary
                if events_summary_path and not Path(events_summary_path).exists():
                    print(f"警告: events_summary.csv文件不存在: {events_summary_path}，将只回测训练集")
                    events_summary_path = None
                
                analyzer.run_grid_backtest(
                    events_json_path=args.events_json,
                    events_dir=args.events_dir,
                    clustering_results_path=args.clustering_results,
                    models_dir=args.models_dir,
                    output_dir=args.output_dir + "/grid_backtest",
                    events_summary_path=events_summary_path,
                )
                print("\n" + "=" * 80)
                print("回测完成！")
                print("=" * 80)
                print(f"\n网格化回测结果已保存在: {args.output_dir}/grid_backtest")
                print("  训练集结果: output/third_round/grid_backtest/train/")
                print("  测试集结果: output/third_round/grid_backtest/test/")
            else:
                # 普通回测模式（原策略）
                summary_df = analyzer.run_backtest(
                    events_json_path=args.events_json,
                    events_dir=args.events_dir,
                    clustering_results_path=args.clustering_results,
                    models_dir=args.models_dir,
                    output_dir=args.output_dir,
                )
                
                print("\n" + "=" * 80)
                print("回测完成！")
                print("=" * 80)
                print(f"\n回测汇总:")
                print(f"  总事件数: {len(summary_df)}")
                if len(summary_df) > 0:
                    print(f"  平均收益率: {summary_df['total_return'].mean():.4f}")
                    print(f"  平均夏普比率: {summary_df['sharpe_ratio'].mean():.4f}")
                    print(f"  平均最大回撤: {summary_df['max_drawdown'].mean():.4f}")
                    print(f"  平均胜率: {summary_df['win_rate'].mean():.4f}")
                    print(f"\n详细结果保存在: {args.output_dir}")
        except Exception as e:
            print(f"\n错误: 回测失败: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    print("\n" + "=" * 80)
    print("第三问分析完成！")
    print("=" * 80)
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())


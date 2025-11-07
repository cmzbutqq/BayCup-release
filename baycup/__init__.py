"""事件驱动型投资分类及套利策略分析系统"""

__version__ = "0.1.0"

from .event_analyzer import EventAnalyzer
from .batch_analyzer import BatchEventAnalyzer
from .visualizer import EventVisualizer
from .impact_kernels import ImpactKernels
from .feature_extractor import EventFeatureExtractor
from .event_clusterer import EventClusterer

# 第三问模块
from .garch_parameter_loader import GARCHParameterLoader
from .early_feature_extractor import EarlyFeatureExtractor
from .classifier_trainer import ClassifierTrainer
from .intensity_predictor import IntensityPredictor
from .volatility_forecaster import VolatilityForecaster
from .strategy_optimizer import StrategyOptimizer
from .backtester import Backtester
from .third_round_analyzer import ThirdRoundAnalyzer

__all__ = [
    'EventAnalyzer',
    'BatchEventAnalyzer',
    'EventVisualizer',
    'ImpactKernels',
    'EventFeatureExtractor',
    'EventClusterer',
    # 第三问模块
    'GARCHParameterLoader',
    'EarlyFeatureExtractor',
    'ClassifierTrainer',
    'IntensityPredictor',
    'VolatilityForecaster',
    'StrategyOptimizer',
    'Backtester',
    'ThirdRoundAnalyzer',
]


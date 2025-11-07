"""概率分布拟合模块"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from scipy import stats
from scipy.optimize import minimize_scalar


class DistributionFitter:
    """概率分布拟合器"""
    
    @staticmethod
    def fit_event_occurrence_distribution(
        event_start_dates: List[datetime],
        cluster_label: int,
        distribution_type: str = "poisson",
    ) -> Dict:
        """
        拟合事件发生概率分布
        
        Parameters
        ----------
        event_start_dates : List[datetime]
            事件开始日期列表（已排序）
        cluster_label : int
            聚类标签（用于记录）
        distribution_type : str, default="poisson"
            分布类型："poisson", "exponential"（用于时间间隔）
        
        Returns
        -------
        Dict
            包含分布类型、参数、拟合优度指标的字典
        """
        if len(event_start_dates) < 2:
            return {
                'cluster_label': cluster_label,
                'distribution_type': distribution_type,
                'error': '样本数不足（至少需要2个事件）',
            }
        
        # 计算事件发生的时间间隔（天数）
        sorted_dates = sorted(event_start_dates)
        intervals = []
        for i in range(1, len(sorted_dates)):
            delta = sorted_dates[i] - sorted_dates[i - 1]
            intervals.append(delta.days)
        
        intervals = np.array(intervals, dtype=float)
        
        if distribution_type == "poisson":
            # 泊松分布：拟合平均发生率（lambda）
            # 使用最大似然估计：lambda = mean(intervals)
            # 但泊松分布通常用于计数，这里使用指数分布更合适
            # 不过，如果用户要求泊松，我们可以计算平均发生率
            total_days = (sorted_dates[-1] - sorted_dates[0]).days
            if total_days > 0:
                lambda_param = len(event_start_dates) / (total_days / 365.25)  # 年化发生率
            else:
                lambda_param = 0.0
            
            # 使用KS检验评估拟合优度
            # 使用指数分布近似（泊松过程的时间间隔服从指数分布）
            if np.mean(intervals) > 0:
                try:
                    fitted_params = stats.expon.fit(intervals, floc=0)
                    ks_stat, p_value = stats.kstest(intervals, lambda x: stats.expon.cdf(x, *fitted_params))
                except:
                    ks_stat, p_value = np.nan, np.nan
            else:
                ks_stat, p_value = np.nan, np.nan
            
            return {
                'cluster_label': cluster_label,
                'distribution_type': 'poisson',
                'lambda': float(lambda_param),
                'mean_interval': float(np.mean(intervals)),
                'ks_statistic': float(ks_stat) if not np.isnan(ks_stat) else None,
                'ks_pvalue': float(p_value) if not np.isnan(p_value) else None,
                'n_events': len(event_start_dates),
                'n_intervals': len(intervals),
            }
        
        elif distribution_type == "exponential":
            # 指数分布：用于时间间隔
            if np.mean(intervals) <= 0:
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'exponential',
                    'error': '时间间隔均值 <= 0',
                }
            
            try:
                # 使用最大似然估计拟合指数分布
                # scale参数 = 1 / lambda = mean
                fitted_params = stats.expon.fit(intervals, floc=0)
                scale = fitted_params[1]  # scale参数
                lambda_param = 1.0 / scale if scale > 0 else np.nan
                
                # KS检验
                ks_stat, p_value = stats.kstest(intervals, lambda x: stats.expon.cdf(x, *fitted_params))
                
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'exponential',
                    'lambda': float(lambda_param) if not np.isnan(lambda_param) else None,
                    'scale': float(scale),
                    'mean_interval': float(np.mean(intervals)),
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(p_value),
                    'n_events': len(event_start_dates),
                    'n_intervals': len(intervals),
                }
            except Exception as e:
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'exponential',
                    'error': str(e),
                }
        
        else:
            return {
                'cluster_label': cluster_label,
                'distribution_type': distribution_type,
                'error': f'不支持的分布类型: {distribution_type}',
            }
    
    @staticmethod
    def fit_duration_distribution(
        durations: List[int],
        cluster_label: int,
        distribution_type: str = "weibull",
    ) -> Dict:
        """
        拟合事件持续概率分布
        
        Parameters
        ----------
        durations : List[int]
            事件持续时间列表（交易日数）
        cluster_label : int
            聚类标签（用于记录）
        distribution_type : str, default="weibull"
            分布类型："exponential", "weibull", "lognormal"
        
        Returns
        -------
        Dict
            包含分布类型、参数、拟合优度指标的字典
        """
        if len(durations) < 3:
            return {
                'cluster_label': cluster_label,
                'distribution_type': distribution_type,
                'error': f'样本数不足（至少需要3个观测值，当前{len(durations)}个）',
            }
        
        durations_array = np.array(durations, dtype=float)
        
        # 过滤非正数
        durations_array = durations_array[durations_array > 0]
        if len(durations_array) < 3:
            return {
                'cluster_label': cluster_label,
                'distribution_type': distribution_type,
                'error': '有效样本数不足（持续时间必须为正数）',
            }
        
        if distribution_type == "exponential":
            try:
                # 指数分布：scale = mean
                fitted_params = stats.expon.fit(durations_array, floc=0)
                scale = fitted_params[1]
                lambda_param = 1.0 / scale if scale > 0 else np.nan
                
                # KS检验
                ks_stat, p_value = stats.kstest(
                    durations_array,
                    lambda x: stats.expon.cdf(x, *fitted_params)
                )
                
                # AIC计算（简化版，使用MLE）
                # AIC = 2k - 2ln(L)，k=参数个数，L=似然函数值
                # 指数分布k=1（只有scale参数）
                n_params = 1
                log_likelihood = np.sum(stats.expon.logpdf(durations_array, *fitted_params))
                aic = 2 * n_params - 2 * log_likelihood
                
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'exponential',
                    'lambda': float(lambda_param) if not np.isnan(lambda_param) else None,
                    'scale': float(scale),
                    'mean': float(np.mean(durations_array)),
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(p_value),
                    'aic': float(aic),
                    'n_samples': len(durations_array),
                }
            except Exception as e:
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'exponential',
                    'error': str(e),
                }
        
        elif distribution_type == "weibull":
            try:
                # 韦伯分布：需要拟合shape参数k和scale参数
                fitted_params = stats.weibull_min.fit(durations_array, floc=0)
                shape = fitted_params[0]  # k参数
                scale = fitted_params[2]  # scale参数
                
                # KS检验
                ks_stat, p_value = stats.kstest(
                    durations_array,
                    lambda x: stats.weibull_min.cdf(x, *fitted_params)
                )
                
                # AIC计算
                n_params = 2  # shape和scale
                log_likelihood = np.sum(stats.weibull_min.logpdf(durations_array, *fitted_params))
                aic = 2 * n_params - 2 * log_likelihood
                
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'weibull',
                    'shape': float(shape),
                    'scale': float(scale),
                    'mean': float(np.mean(durations_array)),
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(p_value),
                    'aic': float(aic),
                    'n_samples': len(durations_array),
                }
            except Exception as e:
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'weibull',
                    'error': str(e),
                }
        
        elif distribution_type == "lognormal":
            try:
                # 对数正态分布：拟合mu和sigma参数
                fitted_params = stats.lognorm.fit(durations_array, floc=0)
                s = fitted_params[0]  # shape参数（sigma）
                scale = fitted_params[2]  # scale参数（exp(mu)）
                mu = np.log(scale) if scale > 0 else np.nan
                sigma = s
                
                # KS检验
                ks_stat, p_value = stats.kstest(
                    durations_array,
                    lambda x: stats.lognorm.cdf(x, *fitted_params)
                )
                
                # AIC计算
                n_params = 2  # mu和sigma
                log_likelihood = np.sum(stats.lognorm.logpdf(durations_array, *fitted_params))
                aic = 2 * n_params - 2 * log_likelihood
                
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'lognormal',
                    'mu': float(mu) if not np.isnan(mu) else None,
                    'sigma': float(sigma),
                    'mean': float(np.mean(durations_array)),
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(p_value),
                    'aic': float(aic),
                    'n_samples': len(durations_array),
                }
            except Exception as e:
                return {
                    'cluster_label': cluster_label,
                    'distribution_type': 'lognormal',
                    'error': str(e),
                }
        
        else:
            return {
                'cluster_label': cluster_label,
                'distribution_type': distribution_type,
                'error': f'不支持的分布类型: {distribution_type}',
            }
    
    @staticmethod
    def select_best_duration_distribution(
        durations: List[int],
        cluster_label: int,
    ) -> Dict:
        """
        自动选择最优的持续时间分布模型
        
        尝试多种分布，使用AIC进行模型选择
        
        Parameters
        ----------
        durations : List[int]
            事件持续时间列表（交易日数）
        cluster_label : int
            聚类标签（用于记录）
        
        Returns
        -------
        Dict
            包含最优分布类型、参数、拟合优度指标的字典
        """
        distribution_types = ["exponential", "weibull", "lognormal"]
        results = []
        
        for dist_type in distribution_types:
            result = DistributionFitter.fit_duration_distribution(
                durations=durations,
                cluster_label=cluster_label,
                distribution_type=dist_type,
            )
            results.append(result)
        
        # 过滤有错误的结果
        valid_results = [r for r in results if 'error' not in r]
        
        if not valid_results:
            return {
                'cluster_label': cluster_label,
                'error': '所有分布拟合都失败了',
                'attempted_distributions': distribution_types,
            }
        
        # 选择AIC最小的分布
        # 注意：如果某些结果没有AIC，则跳过
        results_with_aic = [r for r in valid_results if 'aic' in r]
        
        if not results_with_aic:
            # 如果没有AIC，则选择第一个有效结果
            best_result = valid_results[0]
            best_result['selection_method'] = 'first_valid'
        else:
            best_result = min(results_with_aic, key=lambda x: x['aic'])
            best_result['selection_method'] = 'aic'
            best_result['all_aic'] = {r['distribution_type']: r.get('aic', np.nan) for r in valid_results if 'aic' in r}
        
        return best_result


def fit_distributions_for_clusters(
    cluster_data: Dict[int, Dict],
) -> Dict[int, Dict]:
    """
    对每个聚类类别执行分布拟合
    
    Parameters
    ----------
    cluster_data : Dict[int, Dict]
        按聚类组织的事件数据，格式：
        {
            cluster_id: {
                'start_dates': [...],
                'durations': [...],
                'event_ids': [...]
            }
        }
    
    Returns
    -------
    Dict[int, Dict]
        {
            cluster_id: {
                'occurrence_dist': {...},
                'duration_dist': {...}
            }
        }
    """
    results = {}
    
    for cluster_id, data in cluster_data.items():
        start_dates = data.get('start_dates', [])
        durations = data.get('durations', [])
        
        # 拟合事件发生概率分布
        occurrence_dist = None
        if len(start_dates) >= 2:
            # 尝试泊松分布（实际使用指数分布来近似）
            occurrence_dist = DistributionFitter.fit_event_occurrence_distribution(
                event_start_dates=start_dates,
                cluster_label=cluster_id,
                distribution_type="poisson",
            )
        
        # 拟合事件持续概率分布
        duration_dist = None
        if len(durations) >= 3:
            duration_dist = DistributionFitter.select_best_duration_distribution(
                durations=durations,
                cluster_label=cluster_id,
            )
        
        results[cluster_id] = {
            'occurrence_dist': occurrence_dist,
            'duration_dist': duration_dist,
            'n_events': len(start_dates),
        }
    
    return results


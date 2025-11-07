"""GJR-GARCH模型实现模块"""

from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import warnings
from arch import arch_model
from arch.univariate.base import ARCHModelResult


class GJRGARCHModel:
    """GJR-GARCH模型"""
    
    def __init__(
        self,
        mean: str = 'AR',
        lags: int = 1,
        vol: str = 'GARCH',
        p: int = 1,
        o: int = 1,
        q: int = 1,
        dist: str = 't',
    ):
        """
        初始化GJR-GARCH模型
        
        Parameters
        ----------
        mean : str, default='AR'
            均值方程类型，'AR'表示自回归模型
        lags : int, default=1
            AR模型的滞后阶数，1表示AR(1)
        vol : str, default='GARCH'
            波动率模型类型，'GARCH'表示GARCH模型
        p : int, default=1
            ARCH项阶数
        o : int, default=1
            非对称项阶数（GJR-GARCH的关键参数）
        q : int, default=1
            GARCH项阶数
        dist : str, default='t'
            残差分布类型，'t'表示学生t分布
        """
        self.mean = mean
        self.lags = lags
        self.vol = vol
        self.p = p
        self.o = o
        self.q = q
        self.dist = dist
        self.model_result: Optional[ARCHModelResult] = None
        self.fitted_model = None
    
    def fit(
        self,
        returns: pd.Series,
        jump_dummy: Optional[pd.Series] = None,
        x_vars: Optional[pd.DataFrame] = None,
        update_freq: int = 5,
        disp: str = 'off',
        rescale: bool = True,
    ) -> ARCHModelResult:
        """
        估计模型参数
        
        均值方程：R_t = c + φ₁*R_{t-1} + ε_t
        方差方程：σ²_t = ω + (α + γ*I_{t-1})*ε²_{t-1} + β*σ²_{t-1} + δ_JD*JumpDummy_t
        
        其中 I_{t-1} = 1 if ε_{t-1} < 0 else 0
        
        Parameters
        ----------
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : Optional[pd.Series]
            JumpDummy变量序列（用于控制数据拼接断点）
        x_vars : Optional[pd.DataFrame]
            其他外生变量（X因子），用于扩展模型
        update_freq : int, default=5
            优化过程中的输出频率
        disp : str, default='off'
            是否显示优化过程，'off'表示不显示
        rescale : bool, default=True
            是否缩放数据（将收益率乘以100）以改善优化器收敛
        
        Returns
        -------
        ARCHModelResult
            模型拟合结果对象
        """
        # 移除缺失值
        returns_clean = returns.dropna()
        
        if len(returns_clean) < 50:
            raise ValueError(f"收益率序列长度不足（{len(returns_clean)} < 50），无法估计模型")
        
        # 数据缩放：如果数据规模太小，缩放100倍以改善优化器收敛
        scale_factor = 1.0
        if rescale:
            scale = returns_clean.std()
            if scale < 0.01:  # 如果标准差小于0.01，需要缩放
                scale_factor = 100.0
                returns_clean = returns_clean * scale_factor
        
        # 创建模型
        # 注意：arch库的x参数用于在均值方程中添加外生变量
        # 对于方差方程中的外生变量，需要使用更高级的接口
        # 这里先实现基准模型（不含方差方程外生变量）
        model = arch_model(
            returns_clean,
            mean=self.mean,
            lags=self.lags,
            vol=self.vol,
            p=self.p,
            o=self.o,
            q=self.q,
            dist=self.dist,
            rescale=False,  # 我们已经手动缩放了
        )
        
        # 拟合模型
        try:
            self.model_result = model.fit(
                update_freq=update_freq,
                disp=disp,
            )
        except Exception as e:
            # 如果缩放后仍然失败，尝试不缩放
            if rescale and scale_factor != 1.0:
                print(f"    警告: 缩放后拟合失败，尝试不缩放: {e}")
                returns_original = returns.dropna()
                model = arch_model(
                    returns_original,
                    mean=self.mean,
                    lags=self.lags,
                    vol=self.vol,
                    p=self.p,
                    o=self.o,
                    q=self.q,
                    dist=self.dist,
                    rescale=True,  # 让arch库自动缩放
                )
                self.model_result = model.fit(
                    update_freq=update_freq,
                    disp=disp,
                )
            else:
                raise
        
        self.fitted_model = model
        self.scale_factor = scale_factor
        
        return self.model_result
    
    def fit_with_variance_exog(
        self,
        returns: pd.Series,
        jump_dummy: Optional[pd.Series] = None,
        x_vars: Optional[pd.DataFrame] = None,
        use_mean_exog: bool = True,
        update_freq: int = 5,
        disp: str = 'off',
        rescale: bool = True,
    ) -> ARCHModelResult:
        """
        估计带外生变量的模型（多因子GJR-GARCH-X）
        
        注意：arch库的标准接口不支持直接在方差方程中添加外生变量。
        这里使用变通方法：
        1. 如果use_mean_exog=True，将外生变量添加到均值方程（ARX模型）
        2. 对于方差方程的外生变量，可以通过预处理数据或使用扩展接口
        
        Parameters
        ----------
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : Optional[pd.Series]
            JumpDummy变量序列（用于控制数据拼接断点）
        x_vars : Optional[pd.DataFrame]
            其他外生变量（X因子），包括：
            - 事件特征：Event_Intensity, Kernel_0 到 Kernel_5
            - 市场环境：AvgPE, TurnoverRate1, PanicEmotion
            - 交互项：事件特征 × 市场指标
        use_mean_exog : bool, default=True
            是否将外生变量添加到均值方程
        update_freq : int, default=5
            优化过程中的输出频率
        disp : str, default='off'
            是否显示优化过程
        rescale : bool, default=True
            是否缩放数据（将收益率乘以100）以改善优化器收敛
        
        Returns
        -------
        ARCHModelResult
            模型拟合结果对象
        """
        # 合并所有外生变量
        exog_data = pd.DataFrame(index=returns.index)
        
        if jump_dummy is not None:
            exog_data['jump_dummy'] = jump_dummy
        
        if x_vars is not None:
            for col in x_vars.columns:
                exog_data[col] = x_vars[col]
        
        # 移除缺失值
        returns_clean = returns.dropna()
        
        # 数据缩放：如果数据规模太小，缩放100倍以改善优化器收敛
        scale_factor = 1.0
        if rescale:
            scale = returns_clean.std()
            if scale < 0.01:  # 如果标准差小于0.01，需要缩放
                scale_factor = 100.0
                returns_clean = returns_clean * scale_factor
        
        if use_mean_exog and len(exog_data.columns) > 0:
            exog_clean = exog_data.loc[returns_clean.index]
            
            # 对齐索引（只保留都有数据的行）
            common_index = returns_clean.index.intersection(exog_clean.index)
            returns_aligned = returns_clean.loc[common_index]
            exog_aligned = exog_clean.loc[common_index].dropna()
            
            # 再次对齐
            common_index = returns_aligned.index.intersection(exog_aligned.index)
            returns_aligned = returns_aligned.loc[common_index]
            exog_aligned = exog_aligned.loc[common_index]
            
            if len(returns_aligned) < 50:
                raise ValueError(f"对齐后的收益率序列长度不足（{len(returns_aligned)} < 50）")
            
            # 创建模型（在均值方程中添加外生变量）
            model = arch_model(
                returns_aligned,
                mean='ARX',
                lags=self.lags,
                x=exog_aligned,
                vol=self.vol,
                p=self.p,
                o=self.o,
                q=self.q,
                dist=self.dist,
                rescale=False,  # 我们已经手动缩放了
            )
        else:
            # 不使用外生变量的基准模型
            returns_aligned = returns_clean
            if len(returns_aligned) < 50:
                raise ValueError(f"收益率序列长度不足（{len(returns_aligned)} < 50）")
            
            model = arch_model(
                returns_aligned,
                mean=self.mean,
                lags=self.lags,
                vol=self.vol,
                p=self.p,
                o=self.o,
                q=self.q,
                dist=self.dist,
                rescale=False,  # 我们已经手动缩放了
            )
        
        # 拟合模型
        try:
            self.model_result = model.fit(
                update_freq=update_freq,
                disp=disp,
            )
        except Exception as e:
            # 如果缩放后仍然失败，尝试不缩放或让arch自动缩放
            if rescale and scale_factor != 1.0:
                print(f"    警告: 缩放后拟合失败，尝试不缩放: {e}")
                # 重新准备数据（不缩放）
                returns_original = returns.dropna()
                if use_mean_exog and len(exog_data.columns) > 0:
                    exog_clean = exog_data.loc[returns_original.index]
                    common_index = returns_original.index.intersection(exog_clean.index)
                    returns_aligned = returns_original.loc[common_index]
                    exog_aligned = exog_clean.loc[common_index].dropna()
                    common_index = returns_aligned.index.intersection(exog_aligned.index)
                    returns_aligned = returns_aligned.loc[common_index]
                    exog_aligned = exog_aligned.loc[common_index]
                    if len(returns_aligned) >= 50:
                        model = arch_model(
                            returns_aligned,
                            mean='ARX',
                            lags=self.lags,
                            x=exog_aligned,
                            vol=self.vol,
                            p=self.p,
                            o=self.o,
                            q=self.q,
                            dist=self.dist,
                            rescale=True,  # 让arch库自动缩放
                        )
                        self.model_result = model.fit(
                            update_freq=update_freq,
                            disp=disp,
                        )
                    else:
                        raise ValueError(f"对齐后的收益率序列长度不足（{len(returns_aligned)} < 50）")
                else:
                    if len(returns_original) >= 50:
                        model = arch_model(
                            returns_original,
                            mean=self.mean,
                            lags=self.lags,
                            vol=self.vol,
                            p=self.p,
                            o=self.o,
                            q=self.q,
                            dist=self.dist,
                            rescale=True,  # 让arch库自动缩放
                        )
                        self.model_result = model.fit(
                            update_freq=update_freq,
                            disp=disp,
                        )
                    else:
                        raise ValueError(f"收益率序列长度不足（{len(returns_original)} < 50）")
            else:
                raise
        
        self.fitted_model = model
        self.scale_factor = scale_factor
        
        return self.model_result
    
    @staticmethod
    def select_best_model(
        returns: pd.Series,
        jump_dummy: Optional[pd.Series] = None,
        x_vars_candidates: Optional[Dict[str, pd.DataFrame]] = None,
        criterion: str = 'aic',
    ) -> Dict[str, Any]:
        """
        根据AIC/BIC选择最优的X因子组合
        
        Parameters
        ----------
        returns : pd.Series
            投资组合收益率序列
        jump_dummy : Optional[pd.Series]
            JumpDummy变量序列
        x_vars_candidates : Optional[Dict[str, pd.DataFrame]]
            候选X因子组合，键为组合名称，值为对应的DataFrame
        criterion : str, default='aic'
            模型选择准则：'aic' 或 'bic'
        
        Returns
        -------
        Dict[str, Any]
            最优模型信息：
            - best_model_name: 最优模型名称
            - best_model_result: 最优模型结果
            - best_criterion_value: 最优准则值
            - all_results: 所有候选模型的评估结果
        """
        if criterion not in ['aic', 'bic']:
            raise ValueError(f"不支持的模型选择准则: {criterion}，应为 'aic' 或 'bic'")
        
        all_results = []
        
        # 1. 基准模型（无X因子）
        model_baseline = GJRGARCHModel()
        try:
            result_baseline = model_baseline.fit(returns)
            all_results.append({
                'model_name': 'baseline',
                'x_vars': None,
                'model_result': result_baseline,
                'aic': result_baseline.aic,
                'bic': result_baseline.bic,
            })
        except Exception as e:
            print(f"警告: 基准模型拟合失败: {e}")
        
        # 2. 基准模型+JumpDummy
        if jump_dummy is not None:
            model_jd = GJRGARCHModel()
            try:
                result_jd = model_jd.fit_with_variance_exog(
                    returns,
                    jump_dummy=jump_dummy,
                    x_vars=None,
                )
                all_results.append({
                    'model_name': 'baseline_jd',
                    'x_vars': ['jump_dummy'],
                    'model_result': result_jd,
                    'aic': result_jd.aic,
                    'bic': result_jd.bic,
                })
            except Exception as e:
                print(f"警告: 基准模型+JumpDummy拟合失败: {e}")
        
        # 3. 评估所有候选X因子组合
        if x_vars_candidates:
            for model_name, x_vars_df in x_vars_candidates.items():
                model = GJRGARCHModel()
                try:
                    result = model.fit_with_variance_exog(
                        returns,
                        jump_dummy=jump_dummy,
                        x_vars=x_vars_df,
                    )
                    all_results.append({
                        'model_name': model_name,
                        'x_vars': list(x_vars_df.columns) if x_vars_df is not None else [],
                        'model_result': result,
                        'aic': result.aic,
                        'bic': result.bic,
                    })
                except Exception as e:
                    print(f"警告: 模型 {model_name} 拟合失败: {e}")
        
        if not all_results:
            raise ValueError("没有成功拟合的模型")
        
        # 选择最优模型
        criterion_col = criterion.upper()
        best_result = min(all_results, key=lambda x: x[criterion_col])
        
        return {
            'best_model_name': best_result['model_name'],
            'best_model_result': best_result['model_result'],
            'best_criterion_value': best_result[criterion_col],
            'all_results': all_results,
        }
    
    def predict_volatility(
        self,
        horizon: int = 1,
        start: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        预测条件方差
        
        Parameters
        ----------
        horizon : int, default=1
            预测期数
        start : Optional[int]
            预测起始位置（索引），如果为None则从最后一个观测值开始
        
        Returns
        -------
        pd.DataFrame
            条件方差预测结果
        """
        if self.model_result is None:
            raise ValueError("模型尚未拟合，请先调用fit()方法")
        
        forecast = self.model_result.forecast(horizon=horizon, start=start)
        
        return forecast.variance
    
    def get_model_summary(self) -> str:
        """
        获取模型参数估计结果
        
        Returns
        -------
        str
            模型摘要文本
        """
        if self.model_result is None:
            raise ValueError("模型尚未拟合，请先调用fit()方法")
        
        return str(self.model_result.summary())
    
    def get_model_params(self) -> Dict[str, Any]:
        """
        获取模型参数估计结果（结构化数据）
        
        Returns
        -------
        Dict[str, Any]
            包含参数估计结果的字典：
            - params: 参数估计值
            - std_err: 标准误
            - t_stat: t统计量
            - p_value: p值
            - aic: AIC值
            - bic: BIC值
            - loglikelihood: 对数似然值
        """
        if self.model_result is None:
            raise ValueError("模型尚未拟合，请先调用fit()方法")
        
        result = {
            'params': self.model_result.params.to_dict(),
            'std_err': self.model_result.std_err.to_dict() if hasattr(self.model_result, 'std_err') else {},
            't_stat': {},
            'p_value': {},
            'aic': self.model_result.aic,
            'bic': self.model_result.bic,
            'loglikelihood': self.model_result.loglikelihood,
        }
        
        # 计算t统计量和p值（如果可能）
        if hasattr(self.model_result, 'tvalues'):
            result['t_stat'] = self.model_result.tvalues.to_dict()
        if hasattr(self.model_result, 'pvalues'):
            result['p_value'] = self.model_result.pvalues.to_dict()
        
        return result
    
    def diagnostic_tests(self) -> Dict[str, Any]:
        """
        模型诊断检验
        
        Returns
        -------
        Dict[str, Any]
            诊断检验结果：
            - residuals: 残差序列
            - standardized_residuals: 标准化残差序列
            - arch_lm_test: ARCH效应检验（Ljung-Box检验）
            - jarque_bera_test: 残差正态性检验（Jarque-Bera检验）
        """
        if self.model_result is None:
            raise ValueError("模型尚未拟合，请先调用fit()方法")
        
        residuals = self.model_result.resid
        standardized_residuals = self.model_result.std_resid
        
        # ARCH效应检验
        from statsmodels.stats.diagnostic import acorr_ljungbox
        arch_lm_test = acorr_ljungbox(
            standardized_residuals**2,
            lags=10,
            return_df=True,
        )
        
        # 残差正态性检验
        from scipy.stats import jarque_bera
        jb_stat, jb_pvalue = jarque_bera(standardized_residuals)
        jarque_bera_test = {
            'statistic': jb_stat,
            'pvalue': jb_pvalue,
        }
        
        return {
            'residuals': residuals,
            'standardized_residuals': standardized_residuals,
            'arch_lm_test': arch_lm_test,
            'jarque_bera_test': jarque_bera_test,
        }


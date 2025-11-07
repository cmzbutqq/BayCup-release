"""GARCH参数加载模块"""

import json
from pathlib import Path
from typing import Dict, Optional


class GARCHParameterLoader:
    """GARCH参数加载器"""
    
    # 参数名称映射：JSON中的名称 -> 标准名称
    PARAM_MAPPING = {
        'Const': 'c',  # 均值方程常数项
        'Port...urn[1]': 'phi_1',  # 均值方程AR(1)系数
        'jump_dummy': 'jump_dummy',  # 跳跃虚拟变量
        'Event_Intensity': 'delta_intensity',  # 簇0的外部变量系数
        'Interaction_4_Lag1': 'delta_interaction',  # 簇2的外部变量系数
        'omega': 'omega',  # 方差方程常数项
        'alpha[1]': 'alpha',  # GARCH项系数
        'gamma[1]': 'gamma',  # GJR项系数（杠杆效应）
        'beta[1]': 'beta',  # ARCH项系数
        'nu': 'nu',  # t分布自由度
    }
    
    def __init__(self, json_path: str = "GARCH参数.json"):
        """
        初始化GARCH参数加载器
        
        Parameters
        ----------
        json_path : str, default="GARCH参数.json"
            GARCH参数JSON文件路径（相对于项目根目录）
        """
        self.json_path = Path(json_path)
    
    def load_parameters(self, json_path: Optional[str] = None) -> Dict[int, Dict[str, float]]:
        """
        从JSON文件加载GARCH模型参数
        
        Parameters
        ----------
        json_path : Optional[str]
            可选，覆盖初始化时的路径
        
        Returns
        -------
        Dict[int, Dict[str, float]]
            参数字典，键为聚类标签（0, 1, 2），值为参数字典
            参数字典使用标准名称（c, phi_1, omega, alpha, gamma, beta, nu等）
        
        Raises
        ------
        FileNotFoundError
            如果JSON文件不存在
        ValueError
            如果JSON格式不正确或参数缺失
        """
        if json_path is not None:
            file_path = Path(json_path)
        else:
            file_path = self.json_path
        
        if not file_path.exists():
            raise FileNotFoundError(f"GARCH参数文件不存在: {file_path}")
        
        # 读取JSON文件
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError(f"GARCH参数文件格式错误：期望数组，得到 {type(data)}")
        
        if len(data) != 3:
            raise ValueError(f"GARCH参数文件应包含3个聚类的参数，实际包含 {len(data)} 个")
        
        # 转换参数
        result = {}
        for cluster_label in range(3):
            cluster_params = data[cluster_label]
            if not isinstance(cluster_params, dict):
                raise ValueError(f"聚类 {cluster_label} 的参数格式错误：期望字典，得到 {type(cluster_params)}")
            
            # 映射参数名称
            mapped_params = {}
            for json_key, std_key in self.PARAM_MAPPING.items():
                if json_key in cluster_params:
                    mapped_params[std_key] = float(cluster_params[json_key])
            
            # 验证必需参数
            required_params = ['c', 'phi_1', 'omega', 'alpha', 'gamma', 'beta', 'nu']
            missing_params = [p for p in required_params if p not in mapped_params]
            if missing_params:
                raise ValueError(f"聚类 {cluster_label} 缺少必需参数: {missing_params}")
            
            result[cluster_label] = mapped_params
        
        return result
    
    def get_cluster_parameters(self, cluster_label: int, json_path: Optional[str] = None) -> Dict[str, float]:
        """
        获取指定聚类的GARCH参数
        
        Parameters
        ----------
        cluster_label : int
            聚类标签（0, 1, 2）
        json_path : Optional[str]
            可选，覆盖初始化时的路径
        
        Returns
        -------
        Dict[str, float]
            该聚类的参数字典
        
        Raises
        ------
        ValueError
            如果聚类标签无效
        """
        if cluster_label not in [0, 1, 2]:
            raise ValueError(f"无效的聚类标签: {cluster_label}，应为 0, 1 或 2")
        
        all_params = self.load_parameters(json_path)
        return all_params[cluster_label]


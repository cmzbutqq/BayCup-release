"""数据加载模块测试"""

import pytest
from pathlib import Path
from baycup.data_loader import DataLoader


def test_data_loader_initialization():
    """测试数据加载器初始化"""
    loader = DataLoader()
    assert loader.stock_data_path.exists()
    assert loader.factor_data_path.exists()
    assert loader.risk_free_rate_path.exists()


def test_load_factor_data():
    """测试三因子数据加载"""
    loader = DataLoader()
    
    # 测试流通市值加权因子
    factor_data = loader.load_factor_data(
        factor_type="circulating",
        start_date="2024-09-01",
        end_date="2024-09-30",
    )
    
    assert not factor_data.empty
    assert "RiskPremium" in factor_data.columns
    assert "SMB" in factor_data.columns
    assert "HML" in factor_data.columns
    assert "TradingDate" in factor_data.columns
    
    # 测试总市值加权因子
    factor_data2 = loader.load_factor_data(
        factor_type="total",
        start_date="2024-09-01",
        end_date="2024-09-30",
    )
    
    assert not factor_data2.empty
    assert "RiskPremium" in factor_data2.columns


def test_load_risk_free_rate():
    """测试无风险利率数据加载"""
    loader = DataLoader()
    
    rf_data = loader.load_risk_free_rate(
        start_date="2024-09-01",
        end_date="2024-09-30",
    )
    
    assert not rf_data.empty
    assert "TradingDate" in rf_data.columns
    assert "RiskFreeRate" in rf_data.columns
    assert (rf_data["RiskFreeRate"] >= 0).all()  # 利率应为非负


if __name__ == "__main__":
    pytest.main([__file__])


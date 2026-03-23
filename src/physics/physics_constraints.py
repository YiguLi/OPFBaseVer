"""
物理约束模块
计算储能设备的可行行动边界

输入：P_raw（原始功率）、storage_type（'bess'或'psh'）、soc_current（当前SOC）
输出：可行行动边界 P_tilde
"""

import sys
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any

# 设置UTF-8编码输出
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径，默认为项目根目录下的 config.yaml
        
    Returns:
        配置字典
    """
    if config_path is None:
        # 默认配置文件路径为项目根目录
        config_path = Path(__file__).parent.parent.parent / "config.yaml"
    else:
        config_path = Path(config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def calculate_feasible_power(
    p_raw: float,
    storage_type: str,
    soc_current: float,
    config: Dict[str, Any] = None
) -> float:
    """
    计算可行行动边界
    
    根据公式：
    - 充电（P ≤ 0）时：P_tilde = min(|((SOC_max - SOC_t-1) / (Δt·η)) · E_max|, P_rated)
    - 放电（P > 0）时：P_tilde = min(|(SOC_t-1 / Δt) · E_max · η|, P_rated)
    
    Args:
        p_raw: 原始功率 (MW)，正值为放电/发电，负值为充电/抽水
        storage_type: 储能类型，'bess' 或 'psh'
        soc_current: 当前 SOC 状态 (0-1)
        config: 配置字典，如果为 None 则自动加载
        
    Returns:
        可行行动边界 P_tilde (MW)
        
    Raises:
        ValueError: 如果 storage_type 不是 'bess' 或 'psh'
    """
    # 加载配置
    if config is None:
        config = load_config()
    
    # 验证储能类型
    if storage_type not in ['bess', 'psh']:
        raise ValueError(f"storage_type 必须是 'bess' 或 'psh'，当前值: {storage_type}")
    
    # 获取参数
    storage_config = config['storage'][storage_type]
    time_config = config['time']
    
    E_max = storage_config['max_capacity']  # MWh
    P_rated = storage_config['rated_power']  # MW
    eta = storage_config['efficiency']
    soc_max = storage_config['soc_max']
    soc_min = storage_config['soc_min']
    timestep = time_config['timestep']  # 分钟
    
    # 转换时间步长为小时
    dt = timestep / 60.0
    
    # 计算可行行动边界
    if p_raw <= 0:
        # 充电（抽水）情况
        # P_tilde = min(|((SOC_max - SOC_t-1) / (Δt·η)) · E_max|, P_rated)
        soc_remaining = soc_max - soc_current
        energy_limit = abs((soc_remaining / (dt * eta)) * E_max)
        p_tilde = min(energy_limit, P_rated)
    else:
        # 放电（发电）情况
        # P_tilde = min(|(SOC_t-1 / Δt) · E_max · η|, P_rated)
        soc_available = soc_current - soc_min
        energy_limit = abs((soc_available / dt) * E_max * eta)
        p_tilde = min(energy_limit, P_rated)
    
    return p_tilde


if __name__ == "__main__":
    """测试代码"""
    
    print("=" * 60)
    print("可行行动边界计算测试")
    print("=" * 60)
    
    # 加载配置
    config = load_config()
    
    # 测试 PSH
    print("\n1. 测试 PSH 可行行动边界")
    soc = 0.5
    
    # 测试放电
    p_raw_discharge = 30.0
    p_tilde = calculate_feasible_power(p_raw_discharge, 'psh', soc, config)
    print(f"   当前 SOC: {soc}")
    print(f"   原始功率 P_raw: {p_raw_discharge} MW (放电)")
    print(f"   可行边界 P_tilde: {p_tilde:.2f} MW")
    
    # 测试充电
    p_raw_charge = -30.0
    p_tilde = calculate_feasible_power(p_raw_charge, 'psh', soc, config)
    print(f"\n   原始功率 P_raw: {p_raw_charge} MW (充电)")
    print(f"   可行边界 P_tilde: {p_tilde:.2f} MW")
    
    # 测试 BESS
    print("\n2. 测试 BESS 可行行动边界")
    soc = 0.6
    
    # 测试放电
    p_raw_discharge = 40.0
    p_tilde = calculate_feasible_power(p_raw_discharge, 'bess', soc, config)
    print(f"   当前 SOC: {soc}")
    print(f"   原始功率 P_raw: {p_raw_discharge} MW (放电)")
    print(f"   可行边界 P_tilde: {p_tilde:.2f} MW")
    
    # 测试充电
    p_raw_charge = -40.0
    p_tilde = calculate_feasible_power(p_raw_charge, 'bess', soc, config)
    print(f"\n   原始功率 P_raw: {p_raw_charge} MW (充电)")
    print(f"   可行边界 P_tilde: {p_tilde:.2f} MW")
    
    # 测试边界情况
    print("\n3. 测试边界 SOC 情况")
    
    # SOC 接近满
    soc_high = 0.95
    p_tilde_charge = calculate_feasible_power(-50.0, 'bess', soc_high, config)
    p_tilde_discharge = calculate_feasible_power(50.0, 'bess', soc_high, config)
    print(f"   SOC: {soc_high} (接近满)")
    print(f"   充电可行边界: {p_tilde_charge:.2f} MW")
    print(f"   放电可行边界: {p_tilde_discharge:.2f} MW")
    
    # SOC 接近空
    soc_low = 0.05
    p_tilde_charge = calculate_feasible_power(-50.0, 'bess', soc_low, config)
    p_tilde_discharge = calculate_feasible_power(50.0, 'bess', soc_low, config)
    print(f"\n   SOC: {soc_low} (接近空)")
    print(f"   充电可行边界: {p_tilde_charge:.2f} MW")
    print(f"   放电可行边界: {p_tilde_discharge:.2f} MW")
    
    print("\n" + "=" * 60)

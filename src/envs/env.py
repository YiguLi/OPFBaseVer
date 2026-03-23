"""
强化学习环境
智能体与物理环境（MATPOWER）的交互接口
"""

import math
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Any, Optional

from ..physics.physics_constraints import calculate_feasible_power, load_config
from ..physics.power_flow_controller import PowerFlowController
from ..physics.power_flow_controller_pandapower import PowerFlowControllerPandaPower

# 尝试从新位置导入，如果失败则从旧位置导入（向后兼容）
try:
    from detaillogger import DetailDataLogger
except ImportError:
    from ..utils.detail_data_logger import DetailDataLogger


class DistributionNetworkEnv:
    """
    IEEE 14-bus 配电网强化学习环境
    
    状态空间: [t, SOC_bess, Pri_t, P_pv, P_wt, P_l, Q_l, SOC_psh]
    动作空间: [T_scb, T_oltc_4_7, T_oltc_4_9, T_oltc_5_6, P_psh, P_bess]
    """
    
    def __init__(self, config_path: str = None, flow_backend: str = 'matpower', 
                 enable_detail_logger: bool = False, detail_log_dir: str = None,
                 detail_log_interval: int = 0,
                 normalize_reward: bool = True):
        """
        初始化环境
        
        Args:
            config_path: 配置文件路径
            flow_backend: 潮流计算后端，'matpower' 或 'pandapower'
            enable_detail_logger: 是否启用详细数据日志记录
            detail_log_dir: 详细日志保存目录
            detail_log_interval: 详细日志自动保存间隔（步数），0表示不自动保存
            normalize_reward: 是否对奖励函数各子项进行归一化（True=归一化，False=原始物理量）
        """
        # 加载配置
        self.config = load_config(config_path)
        self.flow_backend = flow_backend
        
        # 初始化详细数据日志记录器
        self.enable_detail_logger = enable_detail_logger
        if self.enable_detail_logger:
            self.detail_logger = DetailDataLogger(
                log_dir=detail_log_dir,
                auto_save_interval=detail_log_interval
            )
        else:
            self.detail_logger = None
        
        # Episode计数器
        self.current_episode = 0
        
        # 时间参数
        self.timestep = self.config['time']['timestep']  # 分钟
        self.episode_length = self.config['time']['episode_length']  # 总步数
        
        # 当前时间步
        self.current_step = 0
        self.current_time = 0  # 当前时间（分钟）
        
        # 储能状态
        self.soc_bess = self.config['storage']['bess']['soc_initial']
        self.soc_psh = self.config['storage']['psh']['soc_initial']
        
        # 上一时刻功率（用于计算启停成本）
        self.p_bess_prev = 0.0
        self.p_psh_prev = 0.0

        # 奖励归一化开关
        self.normalize_reward = normalize_reward

        # PSH 启停统计（按episode重置）
        self.psh_switch_count = 0  # 本日内启停次数（符号类别变化次数）
        self._psh_prev_sign = 0    # 上一步符号类别：-1抽水, 0停止, +1发电

        # 初始化潮流控制器
        backend = (flow_backend or 'matpower').lower()
        # 储能设备安装节点（1-based）
        bess_bus_cfg = int(self.config['storage']['bess'].get('bus', 9))
        psh_bus_cfg = int(self.config['storage']['psh'].get('bus', 9))

        if backend == 'pandapower':
            print("初始化 PandaPower 潮流控制器（使用 lightsim2grid）...")
            self.pf_controller = PowerFlowControllerPandaPower(
                case_file=self.config['system']['case_file'],
                use_lightsim=True,  # 启用 lightsim2grid
                bess_bus=bess_bus_cfg,
                psh_bus=psh_bus_cfg
            )
        else:
            print("初始化 MATPOWER 潮流控制器...")
            self.pf_controller = PowerFlowController(
                case_file=self.config['system']['case_file'],
                bess_bus=bess_bus_cfg,
                psh_bus=psh_bus_cfg
            )
        
        # 加载数据文件
        self._load_data()
        
        # 提取配置参数
        self._extract_params()
        
        # 初始化负荷 PQ 比率
        self._init_pq_ratios()
        
        # 初始化随机起点偏移量
        self.episode_start_offset = 0
        
        print(f"环境初始化完成：{self.episode_length} 步/episode")
        
    def _load_data(self):
        """加载电价、风光出力、负荷数据"""
        # env.py 在 src/envs/ 下，所以需要往上两级到项目根目录
        data_dir = Path(__file__).parent.parent.parent / "data"
        
        # 加载电价和负荷数据
        price_file = data_dir / "electricity_price_5min_normalized.csv"
        self.price_data = pd.read_csv(price_file)
        
        # 加载风光出力数据
        wind_solar_file = data_dir / "wind_solar_5min_3days_normalized.csv"
        self.wind_solar_data = pd.read_csv(wind_solar_file)
        
        # 识别所有00:00时间点的索引（用于随机选择episode起点）
        self._identify_midnight_indices()
        
        print(f"已加载数据文件：")
        print(f"  - 电价/负荷数据: {len(self.price_data)} 条记录")
        print(f"  - 风光数据: {len(self.wind_solar_data)} 条记录")
        print(f"  - 可用的午夜起点: {len(self.valid_midnight_starts)} 个")
        
    def _extract_params(self):
        """提取配置参数"""
        # 储能参数
        self.bess_config = self.config['storage']['bess']
        self.psh_config = self.config['storage']['psh']
        
        # 发电参数
        self.wind_max = self.config['generation']['wind']['max_power']
        self.solar_max = self.config['generation']['solar']['max_power']
        self.load_max = self.config['load']['base_max_power']
        
        # 控制设备参数
        self.scb_levels = self.config['control']['scb'][0]['levels']
        self.oltc_min = self.config['control']['oltc'][0]['min_ratio']
        self.oltc_max = self.config['control']['oltc'][0]['max_ratio']
        self.oltc_step = self.config['control']['oltc'][0]['step_size']
        self.oltc_num_levels = self.config['control']['oltc'][0]['num_levels']
        
        # 约束参数
        self.v_min = self.config['constraints']['voltage']['min']
        self.v_max = self.config['constraints']['voltage']['max']
        
        # 奖励权重
        self.reward_weights = self.config['reward']
        self.beta_psh = self.reward_weights['beta_psh']
        self.beta_bess = self.reward_weights['beta_bess']
        self.beta_cost = self.reward_weights['beta_cost']
        
        # 计算 BESS 退化成本系数
        self.K_deg = (self.bess_config['capital_cost'] / 
                     (self.bess_config['lifetime_cycles'] * 
                      self.bess_config['residual_value']))

        # 构建奖励归一化分母
        self._build_reward_norms()
        
        # 从 case14 提取基础负荷和功率因数
        self._extract_case14_loads()
        
    def _build_reward_norms(self):
        """
        预计算奖励函数各子项的归一化分母。

        归一化原则：每个子项除以其物理上界估计值，使正常运行时取值落入 [0, 1]。
        分母均从 config 动态计算，修改设备参数后自动更新。

        归一化后各子项范围：
          trade_grid / trade_psh / trade_bess : [-1, 1]  （卖电时为负）
          c_deg / c_psh_operation / pay_loss  : [ 0, 1]
          M_psh / M_bess                      : [ 0, 1]
          beta_cost * c_total                 : [ 0, 1]
        归一化后总奖励正常范围约 [-2, 0]，违规时约 [-4, -10]，
        潮流不收敛时固定返回 -100。
        """
        dt = self.timestep / 60.0         # 时间步长（小时）
        price_max   = 1000.0              # CNY/MWh，设计电价上界
        p_loss_max  = 10.0               # MW，保守网损上界
        bess_rated  = float(self.bess_config['rated_power'])   # 50 MW
        psh_rated   = float(self.psh_config['rated_power'])    # 50 MW
        n_buses     = 14                 # IEEE 14-bus
        # 电压越限最大值估算：14 节点 × 单节点最大越限 0.1 p.u.
        v_vio_max   = n_buses * (self.v_max - self.v_min) / 2.0

        self._reward_norms = {
            # 电网交易：满功率购电 × 最高电价
            'trade_grid':       price_max * self.load_max * dt,
            # BESS 退化：满功率充电时最大退化
            'c_deg':            self.K_deg * bess_rated * dt * 1000.0,
            # PSH 启停：当前硬封顶值
            'c_psh_operation':  10000.0,
            # 网损：最大网损 × 最高电价
            'pay_loss':         price_max * p_loss_max * dt,
            # PSH/BESS 曼哈顿距离惩罚：β × 额定功率
            'M_psh':            self.beta_psh * psh_rated,
            'M_bess':           self.beta_bess * bess_rated,
            # PSH/BESS 与电网交易：满功率 × 最高电价
            'trade_psh':        price_max * psh_rated * dt,
            'trade_bess':       price_max * bess_rated * dt,
            # 约束违反惩罚：β_cost × 最大电压越限总和
            'beta_cost_ctotal': self.beta_cost * v_vio_max,
        }

        # 潮流不收敛时的惩罚（归一化 / 非归一化分别取值）
        self._divergence_penalty_norm = -100.0
        self._divergence_penalty_raw  = -1e6

    def _extract_case14_loads(self):
        """
        从 MATPOWER case14 提取所有节点的基础有功和无功负荷，计算功率因数
        """
        # 根据后端选择不同的基础负荷提取方式
        backend = (self.flow_backend or 'matpower').lower()
        if backend == 'pandapower':
            try:
                # 从 PandaPower 的基础网络提取各节点负荷
                net = getattr(self.pf_controller, 'base_net', None)
                if net is None:
                    raise RuntimeError('PandaPower base_net 未初始化')

                self.base_pd = {}
                self.base_qd = {}
                self.base_pf = {}

                # PandaPower 使用 0-based 索引，case14 有 14 个节点
                for bus_idx in range(len(net.bus)):
                    bus_num = bus_idx + 1  # 转为 1-based 以统一后续逻辑
                    # 汇总该节点的所有负荷
                    loads_at_bus = net.load[net.load['bus'] == bus_idx]
                    pd = float(loads_at_bus['p_mw'].sum()) if len(loads_at_bus) > 0 else 0.0
                    qd = float(loads_at_bus['q_mvar'].sum()) if len(loads_at_bus) > 0 else 0.0

                    self.base_pd[bus_num] = pd
                    self.base_qd[bus_num] = qd

                    # 计算功率因数（按约定 pf = Pd/Qd；若 Qd≈0，则设为1.0）
                    if abs(qd) > 1e-6:
                        self.base_pf[bus_num] = pd / qd
                    elif abs(pd) > 1e-6:
                        self.base_pf[bus_num] = 1.0
                    else:
                        self.base_pf[bus_num] = 1.0

                self.total_base_pd = sum(self.base_pd.values())
                self.total_base_qd = sum(self.base_qd.values())

                print(f"(PandaPower) 已提取基础负荷: 总有功 {self.total_base_pd:.1f} MW, 总无功 {self.total_base_qd:.1f} MVar")
            except Exception as e:
                print(f"警告: PandaPower 基础负荷提取失败 ({e})，使用默认值")
                self.base_pd = {}
                self.base_qd = {}
                self.base_pf = {}
                self.total_base_pd = self.load_max
                self.total_base_qd = 0.0
        else:
            try:
                # 通过 Matlab 引擎加载 case14
                self.pf_controller.eng.eval(f"mpc = {self.config['system']['case_file']}();", nargout=0)

                # 提取 bus 表的 Pd（列3，索引2）和 Qd（列4，索引3）
                mpc_bus = self.pf_controller.eng.workspace['mpc']['bus']

                # case14 有 14 个节点
                self.base_pd = {}  # bus -> Pd (MW)
                self.base_qd = {}  # bus -> Qd (MVar)
                self.base_pf = {}  # bus -> power factor (pf = Pd/Qd，若分母为0则设为1)

                for i in range(1, 15):  # 节点编号 1-14
                    pd = float(mpc_bus[i-1, 2])  # Pd 列
                    qd = float(mpc_bus[i-1, 3])  # Qd 列

                    self.base_pd[i] = pd
                    self.base_qd[i] = qd

                    # 计算功率因数，处理零值情况
                    if abs(qd) > 1e-6:
                        self.base_pf[i] = pd / qd
                    elif abs(pd) > 1e-6:
                        # 若 Qd=0 但 Pd≠0，设 pf=1（纯有功）
                        self.base_pf[i] = 1.0
                    else:
                        # 两者都接近零
                        self.base_pf[i] = 1.0

                # 计算总基础负荷（用于归一化）
                self.total_base_pd = sum(self.base_pd.values())
                self.total_base_qd = sum(self.base_qd.values())

                print(f"已从 case14 提取基础负荷:")
                print(f"  - 总有功: {self.total_base_pd:.1f} MW")
                print(f"  - 总无功: {self.total_base_qd:.1f} MVar")

            except Exception as e:
                print(f"警告: 无法从 case14 提取负荷 ({e})，使用默认值")
                # 降级到使用配置中的 pq_ratios
                self.base_pd = {}
                self.base_qd = {}
                self.base_pf = {}
                self.total_base_pd = self.load_max
                self.total_base_qd = 0.0
        
    def _compute_load_profile(self, scale_factor: float) -> Dict[int, Tuple[float, float]]:
        """
        根据需求缩放因子计算各个节点的时间序列负荷
        
        Args:
            scale_factor: 需求缩放因子（当前需求 / 基础总需求）
            
        Returns:
            负荷配置字典，格式为 {bus_num: (Pd_new, Qd_new), ...}
        """
        load_profile = {}
        
        if not self.base_pd or len(self.base_pd) == 0:
            # 如果未能从 case14 提取负荷，返回空字典（使用 case14 默认值）
            return load_profile
        
        for bus_num in range(1, 15):
            if bus_num in self.base_pd:
                pd_base = self.base_pd[bus_num]
                qd_base = self.base_qd[bus_num]
                pf_base = self.base_pf[bus_num]
                
                # 缩放有功负荷
                pd_new = pd_base * scale_factor
                
                # 根据功率因数重新计算无功负荷
                if abs(pf_base) > 1e-6:
                    qd_new = pd_new / pf_base
                else:
                    qd_new = 0.0
                
                load_profile[bus_num] = (pd_new, qd_new)
        
        return load_profile
        
    def _init_pq_ratios(self):
        """初始化负荷有功无功比率"""
        self.pq_ratios = {}
        pq_config = self.config['load']['pq_ratio']
        for key, value in pq_config.items():
            bus_num = int(key.split('_')[1])
            self.pq_ratios[bus_num] = value
    
    def _identify_midnight_indices(self):
        """识别数据中所有00:00时间点，并筛选出有足够后续数据的起点"""
        # 查找所有时间列为 '00:00' 的行索引
        midnight_indices = self.price_data[self.price_data['time'] == '00:00'].index.tolist()
        
        # 筛选出有足够数据的起点（至少需要 episode_length 步数据）
        self.valid_midnight_starts = []
        for idx in midnight_indices:
            # 需保证 idx + episode_length - 1 在范围内，避免最后一步越界
            if idx + self.episode_length < len(self.price_data):
                self.valid_midnight_starts.append(idx)
        
        if len(self.valid_midnight_starts) == 0:
            # 如果没有找到有效的午夜起点，回退到使用索引0
            print("警告: 没有找到有效的午夜起点，将使用索引0")
            self.valid_midnight_starts = [0]
            
    def _get_current_data(self) -> Dict[str, float]:
        """
        获取当前时间步的数据
        
        Returns:
            包含电价、负荷、风光出力的字典
        """
        # 使用当前步数 + episode起点偏移量作为数据索引
        # 电价/负荷数据：直接使用绝对索引（不循环）
        price_idx = self.episode_start_offset + self.current_step
        # 风光数据：使用循环索引（数据量较少，需要循环）
        wind_solar_idx = (self.episode_start_offset + self.current_step) % len(self.wind_solar_data)
        
        # 电价（CNY/MWh）- 第4列（索引3）
        price = self.price_data.iloc[price_idx, 3]
        
        # 负荷（归一化值）- 第3列（索引2）
        demand_norm = self.price_data.iloc[price_idx, 2]
        p_load = demand_norm * self.load_max
        
        # 风光出力（归一化值）
        wind_norm = self.wind_solar_data.iloc[wind_solar_idx, 0]
        solar_norm = self.wind_solar_data.iloc[wind_solar_idx, 1]
        
        p_wind = wind_norm * self.wind_max
        p_solar = solar_norm * self.solar_max
        
        return {
            'price': price,
            'p_load': p_load,
            'p_wind': p_wind,
            'p_solar': p_solar
        }
        
    def _calculate_q_load(self, p_load: float, bus: int) -> float:
        """
        根据有功负荷和 PQ 比率计算无功负荷
        
        Args:
            p_load: 有功负荷 (MW)
            bus: 节点编号
            
        Returns:
            无功负荷 (MVar)
        """
        if bus in self.pq_ratios:
            return p_load * self.pq_ratios[bus]
        return 0.0
        
    def get_state(self) -> np.ndarray:
        """
        获取当前状态

        Returns:
            状态向量 (9维):
              [sin_t, cos_t, SOC_bess, Pri_t_norm,
               P_pv_norm, P_wt_norm, P_l_norm, Q_l_norm, SOC_psh]

        归一化说明:
          - sin/cos(2π*t/1440): 周期性时间特征，范围 [-1, 1]
          - SOC_bess, SOC_psh: 已在 [0, 1]
          - Pri_t_norm = price / 1000.0
          - P_pv_norm  = p_solar / solar_max
          - P_wt_norm  = p_wind  / wind_max
          - P_l_norm   = p_load  / load_max
          - Q_l_norm   = q_load  / load_max
        """
        data = self._get_current_data()

        # 周期性时间编码（1440 min = 1 episode）
        phase = 2.0 * np.pi * self.current_time / 1440.0
        sin_t = np.sin(phase)
        cos_t = np.cos(phase)

        # 计算无功负荷
        q_load = self._calculate_q_load(data['p_load'], 3)

        state = np.array([
            sin_t,                              # 周期时间 sin
            cos_t,                              # 周期时间 cos
            self.soc_bess,                      # SOC_bess  [0, 1]
            data['price'] / 1000.0,             # Pri_t 归一化
            data['p_solar'] / self.solar_max,   # P_pv 归一化
            data['p_wind']  / self.wind_max,    # P_wt 归一化
            data['p_load']  / self.load_max,    # P_l 归一化
            q_load          / self.load_max,    # Q_l 归一化
            self.soc_psh                        # SOC_psh  [0, 1]
        ], dtype=np.float32)

        return state
        
    def _decode_action(self, action: np.ndarray) -> Dict[str, Any]:
        """
        解码动作向量
        
        Args:
            action: [T_scb_level, T_oltc_4_7_level, T_oltc_4_9_level, 
                    T_oltc_5_6_level, P_psh, P_bess]
                    
        Returns:
            解码后的动作字典
        """
        # SCB 档位（0-4）
        scb_level = int(np.clip(action[0], 0, len(self.scb_levels) - 1))
        scb_value = self.scb_levels[scb_level]
        
        # OLTC 档位（0-15）
        oltc_4_7_level = int(np.clip(action[1], 0, self.oltc_num_levels - 1))
        oltc_4_9_level = int(np.clip(action[2], 0, self.oltc_num_levels - 1))
        oltc_5_6_level = int(np.clip(action[3], 0, self.oltc_num_levels - 1))
        
        # 计算 OLTC 变比
        oltc_ratios = {
            '4-7': self.oltc_min + oltc_4_7_level * self.oltc_step,
            '4-9': self.oltc_min + oltc_4_9_level * self.oltc_step,
            '5-6': self.oltc_min + oltc_5_6_level * self.oltc_step
        }
        
        # PSH 和 BESS 功率 (MW)
        p_psh_raw = float(action[4])
        p_bess_raw = float(action[5])
        
        return {
            'scb_value': scb_value,
            'oltc_ratios': oltc_ratios,
            'p_psh_raw': p_psh_raw,
            'p_bess_raw': p_bess_raw,
            'scb_level': scb_level,
            'oltc_levels': {
                '4-7': oltc_4_7_level,
                '4-9': oltc_4_9_level,
                '5-6': oltc_5_6_level
            }
        }
        
    def _apply_feasible_constraints(
        self, 
        p_raw: float, 
        storage_type: str, 
        soc: float
    ) -> Tuple[float, float]:
        """
        应用可行边界约束并计算曼哈顿距离
        
        Args:
            p_raw: 原始功率
            storage_type: 'bess' 或 'psh'
            soc: 当前 SOC
            
        Returns:
            (实际功率, 曼哈顿距离惩罚)
        """
        # 计算可行边界（用于环境执行，仍按 SOC 约束）
        p_tilde = calculate_feasible_power(p_raw, storage_type, soc, self.config)
        
        # 实际功率不能超过可行边界
        if p_raw <= 0:  # 充电
            p_actual = max(p_raw, -p_tilde)
        else:  # 放电
            p_actual = min(p_raw, p_tilde)
        
        # 计算平滑曼哈顿距离（奖励函数用：固定额定功率区间）
        if storage_type == 'bess':
            rated_power = float(self.bess_config['rated_power'])
        else:
            rated_power = float(self.psh_config['rated_power'])

        p_feasible = float(np.clip(p_raw, -rated_power, rated_power))
        delta = p_raw - p_feasible
        manhattan = abs(delta)  # 平滑曼哈顿距离
        
        return p_actual, manhattan
        
    def _calculate_psh_operation_cost(self, p_current: float, p_prev: float) -> float:
        """
        计算 PSH 启停成本（指数级惩罚）

        规则：
        - 使用功率的符号类别 {-1: 抽水, 0: 停止, +1: 发电}。
        - 每当类别发生变化，累计一次启停事件。
          包括 -→+、+→-、±→0、0→± 等都计 1 次。
        - 一天（一个 episode）内：
          * 前 3 次：每次仅施加 3.0 的小额成本（总额 < 10）。
          * 第 4 次及以后：单次成本指数级增长，k 次事件（k>=4）时：1e5 * 2**(k-4)。
        """
        EPSILON = 1e-6

        def sign_cat(x: float) -> int:
            if x > EPSILON:
                return 1
            if x < -EPSILON:
                return -1
            return 0

        curr_sign = sign_cat(p_current)
        prev_sign = sign_cat(p_prev)

        penalty = 0.0
        if curr_sign != prev_sign:
            self.psh_switch_count += 1
            k = self.psh_switch_count
            if k <= 3:
                penalty = 3.0
            else:
                penalty = 1e5 * (2 ** (k - 4))

        # 防止启停惩罚过大导致数值爆炸
        penalty = min(penalty, 1e4)

        # 记录上一步符号（供调试/可能的扩展）
        self._psh_prev_sign = curr_sign
        return penalty
            
    def _calculate_bess_degradation_cost(self, p_bess: float) -> float:
        """
        计算 BESS 退化成本
        
        Args:
            p_bess: BESS 功率 (MW)
            
        Returns:
            退化成本 (CNY)
        """
        # C_deg = K_deg · max(-P, 0) · Δt
        # 只有充电时产生退化成本
        dt_hours = self.timestep / 60.0
        degradation_cost = self.K_deg * max(-p_bess, 0) * dt_hours * 1000  # 转换为 kWh
        
        return degradation_cost
        
    def _update_soc(self, soc: float, power: float, storage_type: str) -> float:
        """
        更新储能 SOC
        
        Args:
            soc: 当前 SOC
            power: 功率 (MW)，正值放电，负值充电
            storage_type: 'bess' 或 'psh'
            
        Returns:
            更新后的 SOC
        """
        if storage_type == 'bess':
            E_max = self.bess_config['max_capacity']
            eta = self.bess_config['efficiency']
        else:  # psh
            E_max = self.psh_config['max_capacity']
            eta = self.psh_config['efficiency']
            
        dt = self.timestep / 60.0  # 转换为小时
        
        if power <= 0:  # 充电
            soc_new = soc - (power * eta * dt) / E_max
        else:  # 放电
            soc_new = soc - (power * dt) / (E_max * eta)
            
        # 限制在 [0, 1] 范围内
        return np.clip(soc_new, 0.0, 1.0)
        
    def _calculate_reward(
        self,
        p_psh_actual: float,
        p_bess_actual: float,
        m_psh: float,
        m_bess: float,
        data: dict,
        bus_voltages: np.ndarray,
        p_loss: float,
        p_grid: float,
        vio_s: float
    ) -> Tuple[float, dict]:
        """
        集中式奖励函数计算方法
        
        该方法集中处理所有奖励函数的计算逻辑。任何对奖励函数的修改只需在此处进行。
        
        Args:
            p_psh_actual: 实际PSH功率 (MW)
            p_bess_actual: 实际BESS功率 (MW)
            m_psh: PSH曼哈顿距离惩罚
            m_bess: BESS曼哈顿距离惩罚
            data: 当前数据 {'price', 'p_load', 'p_wind', 'p_solar'}
            bus_voltages: 节点电压向量
            p_loss: 网损功率 (MW)
            p_grid: 与上级电网的交互功率 (MW)
            vio_s: 潮流收敛违反 (0或1)
            
        Returns:
            (reward, reward_components_dict)
            其中 reward_components_dict 包含所有成本分量
        """
        
        dt_hours = self.timestep / 60.0
        
        # ========== 计算奖励函数各项成本 ==========
        
        # 1. 电网交易成本
        trade_grid = data['price'] * p_grid * dt_hours
        
        # 2. BESS退化成本
        c_deg = self._calculate_bess_degradation_cost(p_bess_actual)
        
        # 3. PSH运行成本（启停成本）
        c_psh_operation = self._calculate_psh_operation_cost(p_psh_actual, self.p_psh_prev)
        
        # 4. 网损成本
        pay_loss = data['price'] * p_loss * dt_hours
        
        # 5. PSH曼哈顿距离惩罚
        M_psh = self.beta_psh * m_psh
        
        # 6. BESS曼哈顿距离惩罚
        M_bess = self.beta_bess * m_bess
        
        # 7. PSH与电网交易
        trade_psh = p_psh_actual * dt_hours * data['price']
        
        # 8. BESS与电网交易
        eta_bess = self.bess_config['efficiency']
        if p_bess_actual <= 0:  # 充电
            trade_bess = p_bess_actual * dt_hours * data['price']
        else:  # 放电
            trade_bess = (p_bess_actual * eta_bess) * dt_hours * data['price']
        
        # ========== 计算成本函数各项（约束违反惩罚） ==========
        
        # 1. 电压越限
        vio_v = self._calculate_voltage_violations(bus_voltages)
        
        # 2. 功率越限（支路）
        vio_p = 0.0
        
        # 3. 电网交互功率越限
        vio_grid = 0.0
        
        # 4. PSH功率越限
        vio_p_psh = (max(0, p_psh_actual - self.psh_config['rated_power']) + 
                     max(0, -self.psh_config['rated_power'] - p_psh_actual))
        
        # 5. PSH SOC越限
        vio_soc_psh = (max(0, self.soc_psh - 1.0) + max(0, 0.0 - self.soc_psh))
        
        # 6. BESS功率越限
        vio_p_bess = (max(0, p_bess_actual - self.bess_config['rated_power']) + 
                      max(0, -self.bess_config['rated_power'] - p_bess_actual))
        
        # 7. BESS SOC越限
        vio_soc_bess = (max(0, self.soc_bess - 1.0) + max(0, 0.0 - self.soc_bess))
        
        # 总成本（约束违反惩罚）
        c_total = (vio_s + vio_v + vio_p + vio_grid + 
                  vio_p_psh + vio_soc_psh +
                  vio_p_bess + vio_soc_bess)
        
        # ========== 计算总奖励 ==========
        # 修改奖励函数只需修改这里！
        if self.normalize_reward:
            # ---------- 归一化模式 ----------
            # 每个子项除以预计算的物理上界，使正常运行时各项均落入 [0, 1]
            norms = self._reward_norms

            def _div(x: float, d: float) -> float:
                """安全除法，防止分母为零"""
                return x / d if d > 0.0 else x

            reward = -(
                _div(trade_grid,            norms['trade_grid'])        +
                _div(c_deg,                 norms['c_deg'])              +
                _div(c_psh_operation,       norms['c_psh_operation'])    +
                _div(pay_loss,              norms['pay_loss'])            +
                _div(trade_psh,             norms['trade_psh'])          +
                _div(trade_bess,            norms['trade_bess'])         +
                _div(self.beta_cost * c_total, norms['beta_cost_ctotal'])+
                _div(M_psh,                 norms['M_psh'])              +
                _div(M_bess,                norms['M_bess'])
            )
        else:
            # ---------- 原始物理量模式 ----------
            reward = -(trade_grid + c_deg + c_psh_operation + pay_loss + trade_psh + trade_bess + self.beta_cost * c_total + M_psh + M_bess)
        #reward = -(M_psh + M_bess)
        
        # ========== 收集所有成本分量（用于日志记录和信息返回） ==========
        reward_components = {
            'reward_total': reward,
            'reward_trade_grid': trade_grid,
            'reward_c_deg': c_deg,
            'reward_c_psh_operation': c_psh_operation,
            'reward_pay_loss': pay_loss,
            'reward_M_psh': M_psh,
            'reward_M_bess': M_bess,
            'reward_trade_psh': trade_psh,
            'reward_trade_bess': trade_bess,
            'vio_s': vio_s,
            'vio_v': vio_v,
            'vio_p': vio_p,
            'vio_grid': vio_grid,
            'vio_p_psh': vio_p_psh,
            'vio_soc_psh': vio_soc_psh,
            'vio_p_bess': vio_p_bess,
            'vio_soc_bess': vio_soc_bess,
            'c_total': c_total,
        }
        
        return reward, reward_components

    def _calculate_voltage_violations(self, bus_voltages: np.ndarray) -> float:
        """
        计算电压越限
        
        Args:
            bus_voltages: 节点电压向量
            
        Returns:
            电压越限惩罚
        """
        violations = 0.0
        for v in bus_voltages:
            violations += max(0, v - self.v_max) + max(0, self.v_min - v)
        return violations
        
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行一步动作
        
        Args:
            action: 动作向量
            
        Returns:
            (next_state, reward, done, info)
        """
        # 解码动作
        decoded_action = self._decode_action(action)
        
        # 应用可行边界约束
        p_psh_actual, m_psh = self._apply_feasible_constraints(
            decoded_action['p_psh_raw'], 'psh', self.soc_psh
        )
        p_bess_actual, m_bess = self._apply_feasible_constraints(
            decoded_action['p_bess_raw'], 'bess', self.soc_bess
        )
        
        # 获取当前数据
        data = self._get_current_data()
        
        # 计算时间序列负荷配置：将归一化需求缩放到各个节点
        if self.total_base_pd > 0:
            scale_factor = data['p_load'] / self.total_base_pd
        else:
            scale_factor = 1.0
        load_profile = self._compute_load_profile(scale_factor)
        
        # 将储能功率按潮流器约定转换符号
        # 当前环境约定: 正值=放电，负值=充电；潮流器约定: 正值=充电(加负荷)，负值=放电(减负荷)
        bess_load = -p_bess_actual
        psh_load = -p_psh_actual
        
        # 运行潮流计算
        pf_results = self.pf_controller.run_power_flow(
            bess_power=bess_load,
            psh_power=psh_load,
            scb_value=decoded_action['scb_value'],
            oltc_ratios=decoded_action['oltc_ratios'],
            load_profile=load_profile,
            wind_power=data['p_wind'],
            solar_power=data['p_solar']
        )
        
        # 检查潮流是否收敛
        if not pf_results['success']:
            # 潮流不收敛，返回大惩罚
            # 归一化模式：-100（与归一化量程对齐）；原始模式：-1e6
            vio_s = 1.0
            reward = self._divergence_penalty_norm if self.normalize_reward else self._divergence_penalty_raw
            done = True
            info = {'convergence': False, 'reason': 'power flow diverged'}
            return self.get_state(), reward, done, info
        else:
            vio_s = 0.0
            
        # 提取潮流结果
        bus_voltages = pf_results['bus_voltages']
        
        # 网损功率（由潮流结果提供，单位 MW）
        p_loss = float(pf_results.get('p_loss', 0.0))
        
        # 计算与上级电网的交互功率（由潮流结果提供，正值表示从电网购电）
        p_grid = float(pf_results.get('p_grid', 0.0))
        
        # ========== 调用集中式奖励函数 ==========
        # 所有奖励计算都在 _calculate_reward() 方法中进行
        reward, reward_components = self._calculate_reward(
            p_psh_actual=p_psh_actual,
            p_bess_actual=p_bess_actual,
            m_psh=m_psh,
            m_bess=m_bess,
            data=data,
            bus_voltages=bus_voltages,
            p_loss=p_loss,
            p_grid=p_grid,
            vio_s=vio_s
        )
        
        # 提取成本分量（为了保持兼容性）
        trade_grid = reward_components['reward_trade_grid']
        c_deg = reward_components['reward_c_deg']
        c_psh_operation = reward_components['reward_c_psh_operation']
        pay_loss = reward_components['reward_pay_loss']
        M_psh = reward_components['reward_M_psh']
        M_bess = reward_components['reward_M_bess']
        trade_psh = reward_components['reward_trade_psh']
        trade_bess = reward_components['reward_trade_bess']
        vio_v = reward_components['vio_v']
        vio_p = reward_components['vio_p']
        vio_grid = reward_components['vio_grid']
        vio_p_psh = reward_components['vio_p_psh']
        vio_soc_psh = reward_components['vio_soc_psh']
        vio_p_bess = reward_components['vio_p_bess']
        vio_soc_bess = reward_components['vio_soc_bess']
        c_total = reward_components['c_total']
        
        # 更新 SOC
        self.soc_bess = self._update_soc(self.soc_bess, p_bess_actual, 'bess')
        self.soc_psh = self._update_soc(self.soc_psh, p_psh_actual, 'psh')
        
        # 更新历史功率
        self.p_bess_prev = p_bess_actual
        self.p_psh_prev = p_psh_actual
        
        # 更新时间步
        self.current_step += 1
        self.current_time += self.timestep
        
        # 检查是否结束
        done = self.current_step >= self.episode_length
        
        # 收集信息
        info = {
            'convergence': True,
            'p_psh_raw': decoded_action['p_psh_raw'],
            'p_psh_actual': p_psh_actual,
            'psh_switch_count': self.psh_switch_count,
            'p_bess_raw': decoded_action['p_bess_raw'],
            'p_bess_actual': p_bess_actual,
            'soc_bess': self.soc_bess,
            'soc_psh': self.soc_psh,
            'trade_grid': trade_grid,
            'trade_psh': trade_psh,
            'trade_bess': trade_bess,
            'c_deg': c_deg,
            'c_psh': c_psh_operation,
            'M_psh': M_psh,
            'M_bess': M_bess,
            'vio_v': vio_v,
            'c_total': c_total,
            'voltage_range': (bus_voltages.min(), bus_voltages.max())
        }
        
        # 记录详细数据到logger
        if self.detail_logger is not None:
            # 准备reward组件
            reward_components = {
                'trade_grid': trade_grid,
                'c_deg': c_deg,
                'c_psh_operation': c_psh_operation,
                'pay_loss': pay_loss,
                'M_psh': M_psh,
                'M_bess': M_bess,
                'trade_psh': trade_psh,
                'trade_bess': trade_bess,
            }
            
            # 准备cost组件
            cost_components = {
                'vio_s': vio_s,
                'vio_v': vio_v,
                'vio_p': vio_p,
                'vio_grid': vio_grid,
                'vio_p_psh': vio_p_psh,
                'vio_soc_psh': vio_soc_psh,
                'vio_p_bess': vio_p_bess,
                'vio_soc_bess': vio_soc_bess,
                'c_total': c_total,
            }
            
            # 准备额外信息
            extra_info = {
                'soc_bess': self.soc_bess,
                'soc_psh': self.soc_psh,
                'p_bess_raw': decoded_action['p_bess_raw'],
                'p_bess_actual': p_bess_actual,
                'p_psh_raw': decoded_action['p_psh_raw'],
                'p_psh_actual': p_psh_actual,
                'psh_switch_count': self.psh_switch_count,
                'scb_value': decoded_action['scb_value'],
                'p_grid': p_grid,
                'p_loss': p_loss,
                'electricity_price': data['price'],
                'p_wind': data['p_wind'],
                'p_solar': data['p_solar'],
                'load_profile': load_profile,  # 记录每个节点的实际负荷
            }
            
            # 记录到logger
            self.detail_logger.log_step(
                episode=self.current_episode,
                step=self.current_step,
                pf_results=pf_results,
                reward=reward,
                reward_components=reward_components,
                cost_components=cost_components,
                action=action,
                state=self.get_state(),
                extra_info=extra_info
            )
        
        # 获取下一个状态
        next_state = self.get_state()
        
        return next_state, reward, done, info
        
    def reset(self) -> np.ndarray:
        """
        重置环境（每次随机选择一个00:00时间点作为起点）
        
        Returns:
            初始状态
        """
        # 随机选择一个有效的午夜起点
        self.episode_start_offset = np.random.choice(self.valid_midnight_starts)
        
        # 重置步数和时间（相对于episode起点）
        self.current_step = 0
        self.current_time = 0
        
        # 重置 SOC
        self.soc_bess = self.bess_config['soc_initial']
        self.soc_psh = self.psh_config['soc_initial']
        
        # 重置历史功率
        self.p_bess_prev = 0.0
        self.p_psh_prev = 0.0
        self.psh_switch_count = 0
        self._psh_prev_sign = 0
        
        # 增加episode计数
        self.current_episode += 1
        
        return self.get_state()
        
    def close(self):
        """关闭环境"""
        if hasattr(self, 'pf_controller'):
            self.pf_controller.close()
        
        # 保存并关闭详细日志记录器
        if self.detail_logger is not None:
            self.detail_logger.save()
            self.detail_logger.print_summary()
            
    def get_action_space_info(self) -> Dict:
        """
        获取动作空间信息
        
        Returns:
            动作空间描述
        """
        return {
            'scb_levels': len(self.scb_levels),
            'oltc_levels': self.oltc_num_levels,
            'p_psh_range': (-self.psh_config['rated_power'], 
                           self.psh_config['rated_power']),
            'p_bess_range': (-self.bess_config['rated_power'], 
                            self.bess_config['rated_power']),
            'action_dim': 6  # [scb_level, 3*oltc_level, p_psh, p_bess]
        }
        
    def get_state_space_info(self) -> Dict:
        """
        获取状态空间信息
        
        Returns:
            状态空间描述
        """
        return {
            'state_dim': 9,
            'state_names': ['sin_t', 'cos_t', 'SOC_bess', 'Pri_t_norm',
                            'P_pv_norm', 'P_wt_norm', 'P_l_norm',
                            'Q_l_norm', 'SOC_psh']
        }


if __name__ == "__main__":
    """测试环境"""
    print("=" * 60)
    print("配电网环境测试")
    print("=" * 60)
    
    # 创建环境
    env = DistributionNetworkEnv()
    
    # 获取空间信息
    action_info = env.get_action_space_info()
    state_info = env.get_state_space_info()
    
    print(f"\n动作空间: {action_info}")
    print(f"状态空间: {state_info}")
    
    # 重置环境
    state = env.reset()
    print(f"\n初始状态: {state}")
    print(f"状态维度: {len(state)}")
    
    # 测试随机动作
    print("\n" + "=" * 60)
    print("测试随机动作")
    print("=" * 60)
    
    for i in range(3):
        print(f"\n步骤 {i+1}:")
        
        # 生成随机动作
        action = np.array([
            np.random.randint(0, action_info['scb_levels']),  # SCB
            np.random.randint(0, action_info['oltc_levels']),  # OLTC 4-7
            np.random.randint(0, action_info['oltc_levels']),  # OLTC 4-9
            np.random.randint(0, action_info['oltc_levels']),  # OLTC 5-6
            np.random.uniform(-30, 30),  # P_psh
            np.random.uniform(-30, 30)   # P_bess
        ])
        
        print(f"  动作: {action}")
        
        # 执行动作
        next_state, reward, done, info = env.step(action)
        
        print(f"  奖励: {reward:.2f}")
        print(f"  SOC_bess: {info['soc_bess']:.4f}")
        print(f"  SOC_psh: {info['soc_psh']:.4f}")
        print(f"  电压范围: {info['voltage_range'][0]:.4f} - {info['voltage_range'][1]:.4f}")
        print(f"  潮流收敛: {info['convergence']}")
        
        if done:
            print("  Episode 结束")
            break
    
    # 关闭环境
    env.close()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

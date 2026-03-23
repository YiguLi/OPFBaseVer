import pandapower as pp
import pandapower.networks as pn
import numpy as np
import copy

try:
    import lightsim2grid
    LIGHTSIM_AVAILABLE = True
except ImportError:
    LIGHTSIM_AVAILABLE = False
    print("警告: lightsim2grid 未安装，将使用默认的 Newton-Raphson 求解器")


class PowerFlowControllerPandaPower:
    """
    电力系统潮流计算控制器 (PandaPower 版本)
    使用 PandaPower 加载 IEEE 14 节点系统并进行潮流计算
    
    功能与 PowerFlowController 完全一致，但使用 PandaPower 替代 MATLAB/MATPOWER
    """
    
    def __init__(self, case_file='case14', use_lightsim=True, bess_bus=9, psh_bus=9):
        """
        初始化 PandaPower 网络并加载 IEEE 14 节点文件
        
        Args:
            case_file: 案例文件名，默认为 'case14'
            use_lightsim: 是否使用 lightsim2grid 作为求解器后端，默认为 True
        """
        print("正在初始化 PandaPower...")
        
        # 配置 lightsim2grid
        self.use_lightsim = use_lightsim and LIGHTSIM_AVAILABLE
        if self.use_lightsim:
            print("使用 lightsim2grid 作为潮流求解器后端")
        else:
            if use_lightsim:
                print("警告: lightsim2grid 不可用，使用默认的 Newton-Raphson 求解器")
            else:
                print("使用默认的 Newton-Raphson 求解器")
        
        print(f"正在加载电力系统案例文件: {case_file}")
        self.case_file = case_file
        
        # 加载 IEEE 14 节点系统
        if case_file == 'case14':
            self.net = pn.case14()
        else:
            raise ValueError(f"不支持的案例文件: {case_file}")
        
        # 保存基础网络副本
        self.base_net = copy.deepcopy(self.net)
        
        # 获取基础数据信息
        self.n_bus = len(self.net.bus)
        self.n_branch = len(self.net.line) + len(self.net.trafo)
        
        # 定义控制设备位置
        # 注意：PandaPower 使用 0-based 索引
        self.scb_bus = 8  # SCB 安装在节点 9 (0-based: 8)
        self.bess_bus = int(bess_bus) - 1  # 配置为 1-based，内部转 0-based
        self.psh_bus = int(psh_bus) - 1
        
        # 查找 OLTC 支路索引
        self.oltc_branches = {
            '4-7': self._find_branch_index(3, 6),  # 0-based
            '4-9': self._find_branch_index(3, 8),  # 0-based
            '5-6': self._find_branch_index(4, 5)   # 0-based
        }
        
        print(f"系统初始化完成: {self.n_bus} 个节点, {self.n_branch} 条支路")
        print(f"SCB 位置: 节点 {self.scb_bus + 1}")  # 显示 1-based
        print(f"OLTC 位置: {list(self.oltc_branches.keys())}")
        
    def _find_branch_index(self, from_bus, to_bus):
        """
        查找支路索引
        
        Args:
            from_bus: 起始节点 (0-based)
            to_bus: 终止节点 (0-based)
            
        Returns:
            支路索引字典 {'type': 'line'/'trafo', 'index': idx}
        """
        # 在 line 中查找
        for idx, row in self.net.line.iterrows():
            if (row['from_bus'] == from_bus and row['to_bus'] == to_bus) or \
               (row['from_bus'] == to_bus and row['to_bus'] == from_bus):
                return {'type': 'line', 'index': idx}
        
        # 在 trafo 中查找
        for idx, row in self.net.trafo.iterrows():
            if (row['hv_bus'] == from_bus and row['lv_bus'] == to_bus) or \
               (row['hv_bus'] == to_bus and row['lv_bus'] == from_bus):
                return {'type': 'trafo', 'index': idx}
        
        raise ValueError(f"未找到支路: {from_bus+1} -> {to_bus+1}")
    
    def run_power_flow(self, bess_power=0, psh_power=0, scb_value=0, oltc_ratios=None,
                       load_profile=None, wind_power=0, solar_power=0):
        """
        运行潮流计算
        
        Args:
            bess_power: BESS 功率 (MW)
                        正值表示充电（增加负载）
                        负值表示放电（减少负载）
            psh_power: PSH 功率 (MW)，符号约定同上
            scb_value: SCB 的无功补偿值 (MVar)，改变节点 9 的 Bs 值
            oltc_ratios: OLTC 变比字典，例如 {'4-7': 0.98, '4-9': 0.97, '5-6': 0.93}
                        如果为 None，则使用默认值
            load_profile: 时间序列负荷字典，格式为 {bus_num: [Pd, Qd], ...}
                         如果提供，将覆盖默认的 case14 负荷
            wind_power: 风电功率 (MW)，注入到风电节点（通常为节点 3）的负值
            solar_power: 光伏功率 (MW)，注入到光伏节点（通常为节点 2）的负值
        
        Returns:
            dict: 包含以下键的字典
                - 'bus_voltages': 所有节点电压幅值 (p.u.)
                - 'bus_angles': 所有节点电压相角 (度)
                - 'branch_loading': 所有线路负载率 (%)
                - 'success': 潮流计算是否收敛
        """
        # 重新加载基础案例
        self.net = copy.deepcopy(self.base_net)
        
        # 1. 注入时间序列负荷和可再生能源
        if load_profile is not None:
            # 更新各节点的负荷配置
            for bus_num, (pd, qd) in load_profile.items():
                bus_idx = bus_num - 1  # 转换为 0-based 索引
                
                # 查找该节点的现有负载
                existing_load = self.net.load[self.net.load['bus'] == bus_idx]
                
                if len(existing_load) > 0:
                    # 修改现有负载
                    load_idx = existing_load.index[0]
                    self.net.load.at[load_idx, 'p_mw'] = pd
                    self.net.load.at[load_idx, 'q_mvar'] = qd
                else:
                    # 创建新负载
                    pp.create_load(self.net, bus=bus_idx, p_mw=pd, q_mvar=qd,
                                  name=f"Load_Bus_{bus_num}")
        
        # 2. 注入风电和光伏（作为负值负荷，表示出力）
        wind_bus = 2   # 0-based，对应节点 3
        solar_bus = 1  # 0-based，对应节点 2
        
        if wind_power != 0:
            # 风电作为负值注入，减少节点 3 的负荷
            existing_load = self.net.load[self.net.load['bus'] == wind_bus]
            
            if len(existing_load) > 0:
                load_idx = existing_load.index[0]
                self.net.load.at[load_idx, 'p_mw'] -= wind_power
            else:
                # 创建新负载（风电为负值）
                pp.create_load(self.net, bus=wind_bus, p_mw=-wind_power, q_mvar=0,
                              name="Wind_Generator")
        
        if solar_power != 0:
            # 光伏作为负值注入，减少节点 2 的负荷
            existing_load = self.net.load[self.net.load['bus'] == solar_bus]
            
            if len(existing_load) > 0:
                load_idx = existing_load.index[0]
                self.net.load.at[load_idx, 'p_mw'] -= solar_power
            else:
                # 创建新负载（光伏为负值）
                pp.create_load(self.net, bus=solar_bus, p_mw=-solar_power, q_mvar=0,
                              name="Solar_Generator")
        
        # 3. 修改 BESS 功率
        if bess_power != 0:
            existing_load = self.net.load[self.net.load['bus'] == self.bess_bus]
            
            if len(existing_load) > 0:
                load_idx = existing_load.index[0]
                self.net.load.at[load_idx, 'p_mw'] += bess_power
            else:
                pp.create_load(self.net, bus=self.bess_bus, p_mw=bess_power, q_mvar=0,
                              name=f"BESS_Bus_{self.bess_bus + 1}")

        # 4. 修改 PSH 功率
        if psh_power != 0:
            existing_load = self.net.load[self.net.load['bus'] == self.psh_bus]
            
            if len(existing_load) > 0:
                load_idx = existing_load.index[0]
                self.net.load.at[load_idx, 'p_mw'] += psh_power
            else:
                pp.create_load(self.net, bus=self.psh_bus, p_mw=psh_power, q_mvar=0,
                              name=f"PSH_Bus_{self.psh_bus + 1}")
        
        # 5. 修改 SCB 值（节点 9 的 Bs）
        if scb_value != 0:
            # 在 PandaPower 中，使用 shunt 元件模拟 SCB
            # 查找现有 shunt
            existing_shunt = self.net.shunt[self.net.shunt['bus'] == self.scb_bus]
            
            if len(existing_shunt) > 0:
                # 修改现有 shunt
                shunt_idx = existing_shunt.index[0]
                self.net.shunt.at[shunt_idx, 'q_mvar'] = scb_value
            else:
                # 创建新 shunt
                pp.create_shunt(self.net, bus=self.scb_bus, q_mvar=scb_value, p_mw=0,
                               name=f"SCB_Bus_{self.scb_bus + 1}")
        
        # 6. 修改 OLTC 变比
        if oltc_ratios is None:
            oltc_ratios = {}
        
        for branch_name, ratio in oltc_ratios.items():
            if branch_name in self.oltc_branches:
                branch_info = self.oltc_branches[branch_name]
                
                if branch_info['type'] == 'trafo':
                    # 变压器变比
                    trafo_idx = branch_info['index']
                    # PandaPower 中变压器变比以百分比表示
                    # ratio = 实际变比，需要转换为 tap_pos
                    # 简化处理：直接修改 tap_pos（假设每档 1.25%）
                    tap_neutral = self.net.trafo.at[trafo_idx, 'tap_neutral']
                    tap_step_percent = self.net.trafo.at[trafo_idx, 'tap_step_percent']
                    
                    # 计算所需的 tap 位置
                    # ratio = 1 + (tap_pos - tap_neutral) * tap_step_percent / 100
                    tap_pos = tap_neutral + (ratio - 1) * 100 / tap_step_percent
                    self.net.trafo.at[trafo_idx, 'tap_pos'] = tap_pos
        
        # 7. 运行潮流计算
        try:
            if self.use_lightsim:
                # 使用 lightsim2grid 求解器
                pp.runpp(self.net, lightsim2grid=True, calculate_voltage_angles=True)
            else:
                # 使用默认的 Newton-Raphson 求解器
                pp.runpp(self.net, calculate_voltage_angles=True)
            success = self.net.converged
        except Exception as e:
            # 如果 lightsim2grid 失败，尝试使用默认求解器
            if self.use_lightsim:
                try:
                    pp.runpp(self.net, calculate_voltage_angles=True)
                    success = self.net.converged
                except Exception as e2:
                    success = False
            else:
                success = False
        
        # 8. 检查收敛性
        if not success:
            return {
                'bus_voltages': None,
                'bus_angles': None,
                'branch_loading': None,
                'success': False
            }
        
        # 9. 提取结果
        # 节点电压幅值 (p.u.)
        bus_voltages = self.net.res_bus['vm_pu'].values
        
        # 节点电压相角 (度)
        bus_angles = self.net.res_bus['va_degree'].values

        # 上级电网有功功率（ext_grid 注入功率，正值表示从上级电网向系统供电）
        p_grid = float(self.net.res_ext_grid['p_mw'].sum())
        
        # 计算网损（有功损耗）
        # 线路损耗：p_from_mw + p_to_mw （两端功率流之和为负表示损耗）
        # 变压器损耗：p_hv_mw + p_lv_mw
        line_loss = 0.0
        if len(self.net.res_line) > 0:
            line_loss = float((self.net.res_line['p_from_mw'] + self.net.res_line['p_to_mw']).sum())
        
        trafo_loss = 0.0
        if len(self.net.res_trafo) > 0:
            trafo_loss = float((self.net.res_trafo['p_hv_mw'] + self.net.res_trafo['p_lv_mw']).sum())
        
        p_loss = line_loss + trafo_loss
        
        # 计算支路负载率
        # 合并 line 和 trafo 的负载率
        line_loading = self.net.res_line['loading_percent'].values if len(self.net.res_line) > 0 else np.array([])
        trafo_loading = self.net.res_trafo['loading_percent'].values if len(self.net.res_trafo) > 0 else np.array([])
        
        # 合并所有支路的负载率
        branch_loading = np.concatenate([line_loading, trafo_loading])
        
        # 获取支路功率
        line_power = np.sqrt(self.net.res_line['p_from_mw']**2 + self.net.res_line['q_from_mvar']**2).values if len(self.net.res_line) > 0 else np.array([])
        trafo_power = np.sqrt(self.net.res_trafo['p_hv_mw']**2 + self.net.res_trafo['q_hv_mvar']**2).values if len(self.net.res_trafo) > 0 else np.array([])
        branch_power = np.concatenate([line_power, trafo_power])
        
        print("潮流计算完成！")
        print(f"节点电压范围: {bus_voltages.min():.4f} - {bus_voltages.max():.4f} p.u.")
        
        return {
            'bus_voltages': bus_voltages,
            'bus_angles': bus_angles,
            'branch_loading': branch_loading,
            'branch_power': branch_power,
            'p_grid': p_grid,
            'p_loss': p_loss,
            'success': True
        }
    
    def get_system_info(self):
        """
        获取系统信息
        
        Returns:
            dict: 系统信息字典
        """
        solver_name = "lightsim2grid" if self.use_lightsim else "Newton-Raphson"
        return {
            'n_bus': self.n_bus,
            'n_branch': self.n_branch,
            'scb_bus': self.scb_bus,
            'oltc_branches': self.oltc_branches,
            'base_mva': self.net.sn_mva,
            'solver': solver_name,
            'lightsim_available': LIGHTSIM_AVAILABLE
        }
    
    def close(self):
        """
        关闭控制器（清理资源）
        """
        print("正在关闭 PandaPower 控制器...")
        # PandaPower 不需要显式关闭
        self.net = None
        print("PandaPower 控制器已关闭")


# 使用示例
if __name__ == "__main__":
    # 创建控制器实例（使用 lightsim2grid）
    controller = PowerFlowControllerPandaPower(use_lightsim=True)
    
    # 获取系统信息
    info = controller.get_system_info()
    print("\n系统信息:")
    print(f"  节点数: {info['n_bus']}")
    print(f"  支路数: {info['n_branch']}")
    print(f"  基准容量: {info['base_mva']} MVA")
    print(f"  求解器: {info['solver']}")
    print(f"  lightsim2grid 可用: {info['lightsim_available']}")
    
    # 测试 1: 基础潮流计算
    print("\n" + "="*50)
    print("测试 1: 基础潮流计算（无控制）")
    print("="*50)
    results1 = controller.run_power_flow()
    if results1['success']:
        print(f"\n所有节点电压 (p.u.):")
        for i, v in enumerate(results1['bus_voltages'], 1):
            print(f"  节点 {i:2d}: {v:.4f}")
    
    # 测试 2: BESS 放电
    print("\n" + "="*50)
    print("测试 2: BESS 放电 10 MW")
    print("="*50)
    results2 = controller.run_power_flow(bess_power=-10)
    
    # 测试 3: 添加 SCB 无功补偿
    print("\n" + "="*50)
    print("测试 3: SCB 无功补偿 10 MVar")
    print("="*50)
    results3 = controller.run_power_flow(scb_value=10)
    
    # 测试 4: 调整 OLTC 变比
    print("\n" + "="*50)
    print("测试 4: 调整 OLTC 变比")
    print("="*50)
    oltc_settings = {
        '4-7': 1.0,
        '4-9': 1.0,
        '5-6': 0.95
    }
    results4 = controller.run_power_flow(oltc_ratios=oltc_settings)
    
    # 测试 5: 综合控制
    print("\n" + "="*50)
    print("测试 5: 综合控制（BESS + SCB + OLTC）")
    print("="*50)
    results5 = controller.run_power_flow(
        bess_power=-15,
        scb_value=20,
        oltc_ratios={'4-7': 0.98, '4-9': 0.97, '5-6': 0.93}
    )
    
    if results5['success']:
        print(f"\n综合控制后节点电压 (p.u.):")
        for i, v in enumerate(results5['bus_voltages'], 1):
            print(f"  节点 {i:2d}: {v:.4f}")
        
        print(f"\n线路功率流 (MVA):")
        for i, p in enumerate(results5['branch_power'], 1):
            print(f"  支路 {i:2d}: {p:.4f}")
    
    # 关闭控制器
    controller.close()

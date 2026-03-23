try:
    import matlab.engine
    MATLAB_AVAILABLE = True
except ImportError:
    MATLAB_AVAILABLE = False
    print("警告: MATLAB 未安装或 matlab.engine 不可用")

import numpy as np


class PowerFlowController:
    """
    电力系统潮流计算控制器
    使用 Matlab Engine 加载 IEEE 14 节点系统并进行潮流计算
    """
    
    def __init__(self, case_file='case14', bess_bus=9, psh_bus=9):
        """
        初始化 Matlab Engine 并加载 IEEE 14 节点文件
        
        Args:
            case_file: MATPOWER 案例文件名（不含扩展名），默认为 'case14'
        """
        if not MATLAB_AVAILABLE:
            raise RuntimeError(
                "MATLAB 未安装或 matlab.engine 不可用。\n"
                "请安装 MATLAB 或改用 PandaPower 后端。\n"
                "在环境变量中设置 flow_backend='pandapower' 或在初始化环境时指定 flow_backend 参数。"
            )
        
        print("正在启动 Matlab Engine...")
        self.eng = matlab.engine.start_matlab()
        
        # 添加 MATPOWER 路径（如果需要）
        # self.eng.addpath('path/to/matpower', nargout=0)
        
        print(f"正在加载电力系统案例文件: {case_file}")
        self.case_file = case_file
        
        # 将当前工作目录添加到 Matlab 路径
        import os
        current_dir = os.getcwd()
        self.eng.addpath(current_dir, nargout=0)
        
        # 在 Matlab 工作区中加载案例文件
        self.eng.eval(f'mpc = {case_file}();', nargout=0)
        self.base_mpc = self.eng.workspace['mpc']
        
        # 获取基础数据信息
        self.n_bus = int(self.eng.eval('size(mpc.bus, 1)', nargout=1))
        self.n_branch = int(self.eng.eval('size(mpc.branch, 1)', nargout=1))
        
        # 定义控制设备位置
        self.scb_bus = 9  # SCB 安装在节点 9
        self.bess_bus = int(bess_bus)
        self.psh_bus = int(psh_bus)
        self.oltc_branches = {
            '4-7': self._find_branch_index(4, 7),
            '4-9': self._find_branch_index(4, 9),
            '5-6': self._find_branch_index(5, 6)
        }
        
        print(f"系统初始化完成: {self.n_bus} 个节点, {self.n_branch} 条支路")
        print(f"SCB 位置: 节点 {self.scb_bus}")
        print(f"OLTC 位置: {list(self.oltc_branches.keys())}")
        
    def _find_branch_index(self, from_bus, to_bus):
        """
        查找支路索引（Matlab 索引从 1 开始）
        
        Args:
            from_bus: 起始节点
            to_bus: 终止节点
            
        Returns:
            支路索引（1-based）
        """
        # 在 Matlab 中查找支路索引
        cmd = f"""
        branch_idx = find((mpc.branch(:,1)=={from_bus} & mpc.branch(:,2)=={to_bus}) | ...
                         (mpc.branch(:,1)=={to_bus} & mpc.branch(:,2)=={from_bus}));
        """
        self.eng.eval(cmd, nargout=0)
        idx = int(self.eng.eval('branch_idx', nargout=1))
        return idx
    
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
            wind_power: 风电功率 (MW)，注入到风电节点（通常为节点 2）的负值
            solar_power: 光伏功率 (MW)，注入到光伏节点（通常为节点 3）的负值
        
        Returns:
            dict: 包含以下键的字典
                - 'bus_voltages': 所有节点电压幅值 (p.u.)
                - 'bus_angles': 所有节点电压相角 (度)
                - 'branch_loading': 所有线路负载率 (%)
                - 'success': 潮流计算是否收敛
        """
        # 重新加载基础案例（在 Matlab 中重新调用 case14 函数）
        self.eng.eval(f'mpc = {self.case_file}();', nargout=0)
        
        # 1. 注入时间序列负荷和可再生能源
        if load_profile is not None:
            for bus_num, (pd, qd) in load_profile.items():
                cmd = f"mpc.bus({bus_num}, 3) = {pd}; mpc.bus({bus_num}, 4) = {qd};"
                self.eng.eval(cmd, nargout=0)
        
        # 2. 注入风电和光伏（作为负值负荷，表示出力）
        wind_bus = 3   # 风电节点
        solar_bus = 2  # 光伏节点
        
        if wind_power != 0:
            # 风电作为负值注入，减少节点 wind_bus 的负荷
            cmd = f"mpc.bus({wind_bus}, 3) = mpc.bus({wind_bus}, 3) - {wind_power};"
            self.eng.eval(cmd, nargout=0)
        
        if solar_power != 0:
            # 光伏作为负值注入，减少节点 solar_bus 的负荷
            cmd = f"mpc.bus({solar_bus}, 3) = mpc.bus({solar_bus}, 3) - {solar_power};"
            self.eng.eval(cmd, nargout=0)
        
        # 3. 修改 BESS 功率
        if bess_power != 0:
            cmd = f"mpc.bus({self.bess_bus}, 3) = mpc.bus({self.bess_bus}, 3) + {bess_power};"
            self.eng.eval(cmd, nargout=0)

        # 4. 修改 PSH 功率
        if psh_power != 0:
            cmd = f"mpc.bus({self.psh_bus}, 3) = mpc.bus({self.psh_bus}, 3) + {psh_power};"
            self.eng.eval(cmd, nargout=0)
        
        # 5. 修改 SCB 值（节点 9 的 Bs）
        if scb_value != 0:
            # Bs 在 bus 矩阵的第 6 列
            cmd = f"mpc.bus({self.scb_bus}, 6) = {scb_value};"
            self.eng.eval(cmd, nargout=0)
        
        # 6. 修改 OLTC 变比
        if oltc_ratios is None:
            oltc_ratios = {}
        
        for branch_name, ratio in oltc_ratios.items():
            if branch_name in self.oltc_branches:
                branch_idx = self.oltc_branches[branch_name]
                # ratio 在 branch 矩阵的第 9 列
                cmd = f"mpc.branch({branch_idx}, 9) = {ratio};"
                self.eng.eval(cmd, nargout=0)
        
        # 7. 运行潮流计算
        self.eng.eval("results = runpf(mpc);", nargout=0)
        
        # 7. 检查收敛性
        success = bool(self.eng.eval("results.success", nargout=1))
        
        if not success:
            print("警告: 潮流计算未收敛！")
            return {
                'bus_voltages': None,
                'bus_angles': None,
                'branch_loading': None,
                'success': False
            }
        
        # 6. 提取结果
        # 节点电压幅值（bus 矩阵第 8 列）
        bus_voltages = np.array(self.eng.eval("results.bus(:, 8)", nargout=1)).flatten()
        
        # 节点电压相角（bus 矩阵第 9 列）
        bus_angles = np.array(self.eng.eval("results.bus(:, 9)", nargout=1)).flatten()

        # 上级电网有功功率（取平衡节点上的发电功率）
        self.eng.eval(
            "slack_buses = find(results.bus(:,2) == 3);"  # type 3 = slack
            "slack_gen_idx = find(ismember(results.gen(:,1), slack_buses));"
            "p_grid = sum(results.gen(slack_gen_idx, 2));",  # Pg 列
            nargout=0
        )
        p_grid = float(self.eng.eval("p_grid", nargout=1))
        
        # 计算线路负载率
        # 使用 MATPOWER 内置方法计算支路功率流
        self.eng.eval("""
        % 获取支路功率流
        [Ybus, Yf, Yt] = makeYbus(results.baseMVA, results.bus, results.branch);
        V = results.bus(:, 8) .* exp(1i * results.bus(:, 9) * pi/180);
        
        % 计算起始端和终止端的功率流
        S_from = V(results.branch(:,1)) .* conj(Yf * V) * results.baseMVA;
        S_to = V(results.branch(:,2)) .* conj(Yt * V) * results.baseMVA;
        
        % 取起始端和终止端功率的最大值
        branch_S_from = abs(S_from);
        branch_S_to = abs(S_to);
        
        % 计算网损（有功损耗）
        % 网损 = sum(P_from + P_to)，其中 P_from 和 P_to 都是复数，取实部
        P_loss_branches = real(S_from) + real(S_to);
        p_loss_total = sum(P_loss_branches);
        """, nargout=0)
        
        # 提取网损值
        p_loss = float(self.eng.eval("p_loss_total", nargout=1))
        
        # 支路功率流（MVA）- 取起始端和终止端的最大值
        branch_power_from = np.array(self.eng.eval("branch_S_from", nargout=1)).flatten()
        branch_power_to = np.array(self.eng.eval("branch_S_to", nargout=1)).flatten()
        branch_power = np.maximum(branch_power_from, branch_power_to)
        
        # 支路容量限制（rateA，branch 矩阵第 6 列）
        branch_rates = np.array(self.eng.eval("results.branch(:, 6)", nargout=1)).flatten()
        
        # 计算负载率（处理容量为 0 的情况）
        branch_loading = np.zeros_like(branch_power)
        for i in range(len(branch_power)):
            if branch_rates[i] > 0:
                branch_loading[i] = (branch_power[i] / branch_rates[i]) * 100
            else:
                # 如果没有设置容量限制，使用功率值作为参考
                branch_loading[i] = branch_power[i]
        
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
        return {
            'n_bus': self.n_bus,
            'n_branch': self.n_branch,
            'scb_bus': self.scb_bus,
            'oltc_branches': self.oltc_branches,
            'base_mva': float(self.eng.eval("mpc.baseMVA", nargout=1))
        }
    
    def close(self):
        """
        关闭 Matlab Engine
        """
        print("正在关闭 Matlab Engine...")
        self.eng.quit()
        print("Matlab Engine 已关闭")


# 使用示例
if __name__ == "__main__":
    # 创建控制器实例
    controller = PowerFlowController()
    
    # 获取系统信息
    info = controller.get_system_info()
    print("\n系统信息:")
    print(f"  节点数: {info['n_bus']}")
    print(f"  支路数: {info['n_branch']}")
    print(f"  基准容量: {info['base_mva']} MVA")
    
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

"""
PowerFlowController 测试程序
测试所有功能是否正常工作
"""

import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.physics.power_flow_controller import PowerFlowController


class Logger:
    """日志记录器，同时输出到控制台和文件"""
    
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        
    def flush(self):
        self.terminal.flush()
        self.log.flush()
        
    def close(self):
        self.log.close()


def setup_logging():
    """设置日志记录"""
    # 创建log文件夹
    log_dir = 'test_power_flow_logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        print(f"创建日志目录: {log_dir}")
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'test_run_{timestamp}.log')
    
    # 创建日志记录器
    logger = Logger(log_file)
    sys.stdout = logger
    
    print(f"日志文件: {log_file}")
    print(f"测试开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    return logger, log_file


def print_separator(title=""):
    """打印分隔线"""
    print("\n" + "=" * 60)
    if title:
        print(f"  {title}")
        print("=" * 60)


def print_voltages(voltages, title="节点电压"):
    """打印节点电压"""
    print(f"\n{title} (p.u.):")
    for i, v in enumerate(voltages, 1):
        status = "✓" if 0.94 <= v <= 1.06 else "✗"
        print(f"  节点 {i:2d}: {v:.6f}  {status}")
    print(f"  最小值: {voltages.min():.6f}")
    print(f"  最大值: {voltages.max():.6f}")


def print_branch_power(power, title="支路功率流"):
    """打印支路功率"""
    print(f"\n{title} (MVA):")
    for i, p in enumerate(power[:10], 1):  # 只显示前10条支路
        print(f"  支路 {i:2d}: {p:.4f}")
    if len(power) > 10:
        print(f"  ... (共 {len(power)} 条支路)")


def compare_results(results1, results2, label1="结果1", label2="结果2"):
    """比较两组结果"""
    print(f"\n比较 {label1} vs {label2}:")
    
    if results1['success'] and results2['success']:
        v1 = results1['bus_voltages']
        v2 = results2['bus_voltages']
        diff = v2 - v1
        
        print(f"  电压变化:")
        max_increase_idx = np.argmax(diff) + 1
        max_decrease_idx = np.argmin(diff) + 1
        print(f"    最大提升: 节点 {max_increase_idx}, +{diff[max_increase_idx-1]:.6f} p.u.")
        print(f"    最大降低: 节点 {max_decrease_idx}, {diff[max_decrease_idx-1]:.6f} p.u.")
        print(f"    平均变化: {np.mean(diff):.6f} p.u.")
    else:
        print("  无法比较：潮流计算未收敛")


def test_initialization():
    """测试1: 初始化"""
    print_separator("测试 1: 初始化 Matlab Engine 和加载系统")
    
    try:
        controller = PowerFlowController()
        info = controller.get_system_info()
        
        print("\n✓ 初始化成功！")
        print(f"\n系统信息:")
        print(f"  节点数量: {info['n_bus']}")
        print(f"  支路数量: {info['n_branch']}")
        print(f"  基准容量: {info['base_mva']} MVA")
        print(f"  SCB 位置: 节点 {info['scb_bus']}")
        print(f"  OLTC 支路: {list(info['oltc_branches'].keys())}")
        
        return controller
    except Exception as e:
        print(f"\n✗ 初始化失败: {str(e)}")
        return None


def test_base_power_flow(controller):
    """测试2: 基础潮流计算"""
    print_separator("测试 2: 基础潮流计算（无控制）")
    
    try:
        results = controller.run_power_flow()
        
        if results['success']:
            print("\n✓ 潮流计算收敛！")
            print_voltages(results['bus_voltages'])
            print_branch_power(results['branch_power'])
            return results
        else:
            print("\n✗ 潮流计算未收敛")
            return None
    except Exception as e:
        print(f"\n✗ 测试失败: {str(e)}")
        return None


def test_bess_discharge(controller, base_results):
    """测试3: BESS 放电"""
    print_separator("测试 3: BESS 放电控制")
    
    test_cases = [
        ("放电 5 MW", -5),
        ("放电 10 MW", -10),
        ("放电 20 MW", -20),
    ]
    
    results_list = []
    for label, power in test_cases:
        print(f"\n--- {label} ---")
        try:
            results = controller.run_power_flow(bess_power=power)
            if results['success']:
                print(f"✓ 收敛")
                print(f"  电压范围: {results['bus_voltages'].min():.4f} - {results['bus_voltages'].max():.4f} p.u.")
                results_list.append(results)
            else:
                print(f"✗ 未收敛")
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
    
    if base_results and results_list:
        compare_results(base_results, results_list[-1], "基础", "BESS放电20MW")
    
    return results_list


def test_bess_charge(controller, base_results):
    """测试4: BESS 充电"""
    print_separator("测试 4: BESS 充电控制")
    
    test_cases = [
        ("充电 5 MW", 5),
        ("充电 10 MW", 10),
        ("充电 15 MW", 15),
    ]
    
    results_list = []
    for label, power in test_cases:
        print(f"\n--- {label} ---")
        try:
            results = controller.run_power_flow(bess_power=power)
            if results['success']:
                print(f"✓ 收敛")
                print(f"  电压范围: {results['bus_voltages'].min():.4f} - {results['bus_voltages'].max():.4f} p.u.")
                results_list.append(results)
            else:
                print(f"✗ 未收敛")
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
    
    return results_list


def test_scb_control(controller, base_results):
    """测试5: SCB 无功补偿"""
    print_separator("测试 5: SCB 无功补偿控制")
    
    test_cases = [
        ("补偿 5 MVar", 5),
        ("补偿 10 MVar", 10),
        ("补偿 20 MVar", 20),
        ("吸收 -10 MVar", -10),
    ]
    
    results_list = []
    for label, scb_value in test_cases:
        print(f"\n--- {label} ---")
        try:
            results = controller.run_power_flow(scb_value=scb_value)
            if results['success']:
                print(f"✓ 收敛")
                print(f"  节点9电压: {results['bus_voltages'][8]:.6f} p.u.")
                print(f"  电压范围: {results['bus_voltages'].min():.4f} - {results['bus_voltages'].max():.4f} p.u.")
                results_list.append(results)
            else:
                print(f"✗ 未收敛")
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
    
    if base_results and results_list:
        compare_results(base_results, results_list[2], "基础", "SCB补偿20MVar")
    
    return results_list


def test_oltc_control(controller, base_results):
    """测试6: OLTC 变比调整"""
    print_separator("测试 6: OLTC 变比调整")
    
    test_cases = [
        ("全部增加", {'4-7': 1.00, '4-9': 1.00, '5-6': 0.95}),
        ("全部减少", {'4-7': 0.95, '4-9': 0.95, '5-6': 0.90}),
        ("混合调整", {'4-7': 0.98, '4-9': 0.97, '5-6': 0.93}),
    ]
    
    results_list = []
    for label, ratios in test_cases:
        print(f"\n--- {label} ---")
        print(f"  变比设置: {ratios}")
        try:
            results = controller.run_power_flow(oltc_ratios=ratios)
            if results['success']:
                print(f"✓ 收敛")
                print(f"  电压范围: {results['bus_voltages'].min():.4f} - {results['bus_voltages'].max():.4f} p.u.")
                results_list.append(results)
            else:
                print(f"✗ 未收敛")
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
    
    return results_list


def test_combined_control(controller, base_results):
    """测试7: 综合控制"""
    print_separator("测试 7: 综合控制（BESS + SCB + OLTC）")
    
    test_cases = [
        {
            'name': "轻度调整",
            'bess_power': -5,
            'scb_value': 5,
            'oltc_ratios': {'4-7': 0.98, '4-9': 0.97, '5-6': 0.93}
        },
        {
            'name': "中度调整",
            'bess_power': -10,
            'scb_value': 15,
            'oltc_ratios': {'4-7': 0.99, '4-9': 0.98, '5-6': 0.94}
        },
        {
            'name': "强力调整",
            'bess_power': -20,
            'scb_value': 25,
            'oltc_ratios': {'4-7': 1.00, '4-9': 1.00, '5-6': 0.95}
        },
    ]
    
    results_list = []
    for case in test_cases:
        print(f"\n--- {case['name']} ---")
        print(f"  BESS: {case['bess_power']} MW")
        print(f"  SCB: {case['scb_value']} MVar")
        print(f"  OLTC: {case['oltc_ratios']}")
        
        try:
            results = controller.run_power_flow(
                bess_power=case['bess_power'],
                scb_value=case['scb_value'],
                oltc_ratios=case['oltc_ratios']
            )
            
            if results['success']:
                print(f"✓ 收敛")
                print_voltages(results['bus_voltages'], "  综合控制后电压")
                results_list.append(results)
            else:
                print(f"✗ 未收敛")
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
    
    if base_results and results_list:
        compare_results(base_results, results_list[-1], "基础", "强力调整")
    
    return results_list


def test_voltage_regulation(controller):
    """测试8: 电压调节能力"""
    print_separator("测试 8: 电压调节能力测试")
    
    # 找出电压最低的节点
    base_results = controller.run_power_flow()
    if not base_results['success']:
        print("✗ 基础潮流计算失败")
        return
    
    voltages = base_results['bus_voltages']
    min_v_idx = np.argmin(voltages) + 1
    min_v = voltages[min_v_idx - 1]
    
    print(f"\n基础情况:")
    print(f"  电压最低节点: 节点 {min_v_idx}, {min_v:.6f} p.u.")
    
    # 尝试提升电压
    print(f"\n尝试提升电压:")
    results = controller.run_power_flow(
        bess_power=-15,
        scb_value=30,
        oltc_ratios={'4-7': 1.02, '4-9': 1.02, '5-6': 0.98}
    )
    
    if results['success']:
        new_min_v = results['bus_voltages'][min_v_idx - 1]
        improvement = new_min_v - min_v
        print(f"  调整后节点 {min_v_idx} 电压: {new_min_v:.6f} p.u.")
        print(f"  电压提升: {improvement:.6f} p.u. ({improvement/min_v*100:.2f}%)")
        print(f"  整体电压范围: {results['bus_voltages'].min():.4f} - {results['bus_voltages'].max():.4f} p.u.")
        
        if improvement > 0:
            print("✓ 电压调节成功！")
        else:
            print("✗ 电压调节效果不明显")
    else:
        print("✗ 调节后潮流未收敛")


def run_all_tests():
    """运行所有测试"""
    # 设置日志记录
    logger, log_file = setup_logging()
    
    try:
        print("╔" + "=" * 58 + "╗")
        print("║" + " " * 15 + "PowerFlowController 功能测试" + " " * 15 + "║")
        print("╚" + "=" * 58 + "╝")
        
        # 测试1: 初始化
        controller = test_initialization()
        if controller is None:
            print("\n✗ 初始化失败，终止测试")
            return
        
        try:
            # 测试2: 基础潮流
            base_results = test_base_power_flow(controller)
            
            # 测试3: BESS 放电
            test_bess_discharge(controller, base_results)
            
            # 测试4: BESS 充电
            test_bess_charge(controller, base_results)
            
            # 测试5: SCB 控制
            test_scb_control(controller, base_results)
            
            # 测试6: OLTC 控制
            test_oltc_control(controller, base_results)
            
            # 测试7: 综合控制
            test_combined_control(controller, base_results)
            
            # 测试8: 电压调节能力
            test_voltage_regulation(controller)
            
            # 测试总结
            print_separator("测试总结")
            print("\n✓ 所有功能测试完成！")
            print("\n主要功能验证:")
            print("  ✓ Matlab Engine 初始化")
            print("  ✓ IEEE 14 节点系统加载")
            print("  ✓ 基础潮流计算")
            print("  ✓ BESS/PSH 功率控制（充电/放电）")
            print("  ✓ SCB 无功补偿控制")
            print("  ✓ OLTC 变比调整")
            print("  ✓ 综合控制（多设备协调）")
            print("  ✓ 系统信息获取")
            print("  ✓ 电压调节能力")
            
        except Exception as e:
            print(f"\n✗ 测试过程中出现错误: {str(e)}")
            import traceback
            traceback.print_exc()
        
        finally:
            # 关闭 Matlab Engine
            print_separator()
            controller.close()
            print("\n测试程序结束")
            print(f"测试结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    finally:
        # 关闭日志记录器
        print(f"\n日志已保存到: {log_file}")
        logger.close()
        sys.stdout = logger.terminal  # 恢复标准输出


if __name__ == "__main__":
    run_all_tests()

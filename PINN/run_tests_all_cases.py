#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量测试 4D Flow 单步 & 多步 PINN 模型（完整数据集）

功能：
- 自动遍历 /data1/raw_data 下所有包含 flowfield*/ 目录的 4D Flow case
- 对每个 case：
  - 使用 single_step/models/model_best.pth 做单步测试
  - 使用 multi_step/models/model_best.pth 做多步测试
- 结果分别保存到：
  - 单步:   /data1/GroupData/qiuweixiu/Pinn/104dflow/single_step/<case_name>
  - 多步:   /data1/GroupData/qiuweixiu/Pinn/104dflow/multi_step/<case_name>

注意：
- 指标包括 u/v/w/velocity 的 RMSE、NRMSE、CC 等，已在各自 test.py 中实现。
"""

import sys
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


def find_4dflow_cases(base_dir: Path):
    """在 base_dir 下查找所有包含 flowfield*/ 目录的 case 目录"""
    cases = []
    if not base_dir.exists():
        print(f"[警告] 数据目录不存在: {base_dir}")
        return cases
    
    for sub in sorted(base_dir.iterdir()):
        if not sub.is_dir():
            continue
        # 是否包含 flowfield 或 flowfield-xxx 目录
        flow_dirs = list(sub.glob("flowfield*"))
        if any(d.is_dir() for d in flow_dirs):
            cases.append(sub)
    return cases


def main():
    parser = argparse.ArgumentParser(description="批量测试 4D Flow 单步 & 多步 PINN 模型")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data1/raw_data",
        help="4D Flow 数据根目录（包含多个 case 子目录）",
    )
    parser.add_argument(
        "--single_model",
        type=str,
        default="single_step/models/model_best.pth",
        help="单步模型路径（相对当前脚本目录或绝对路径）",
    )
    parser.add_argument(
        "--multi_model",
        type=str,
        default="multi_step/models/model_best.pth",
        help="多步模型路径（相对当前脚本目录或绝对路径）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="计算设备 (cuda:0, cuda:1, cpu, ...)",
    )
    parser.add_argument(
        "--viscosity",
        type=float,
        default=0.00345,
        help="粘度系数",
    )
    parser.add_argument(
        "--cases",
        type=str,
        nargs="*",
        default=None,
        help="只测试指定的 case 名称（如 B12季洪飞），不指定则测试全部",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).parent.resolve()
    data_root = Path(args.data_root)

    # 导入单步/多步测试函数
    sys.path.insert(0, str(root_dir / "single_step"))
    sys.path.insert(0, str(root_dir / "multi_step"))
    from single_step.test import test_single_step
    from multi_step.test import test_multi_step

    # 解析模型路径
    single_model_path = Path(args.single_model)
    if not single_model_path.is_absolute():
        single_model_path = (root_dir / single_model_path).resolve()
    multi_model_path = Path(args.multi_model)
    if not multi_model_path.is_absolute():
        multi_model_path = (root_dir / multi_model_path).resolve()

    print("=" * 80)
    print("批量测试 4D Flow 单步 & 多步 PINN 模型")
    print("=" * 80)
    print(f"数据根目录: {data_root}")
    print(f"单步模型:   {single_model_path}")
    print(f"多步模型:   {multi_model_path}")
    print(f"设备:       {args.device}")
    print(f"粘度:       {args.viscosity}")
    print()

    cases = find_4dflow_cases(data_root)
    if args.cases:
        # 仅保留指定的 case
        name_set = set(args.cases)
        cases = [c for c in cases if c.name in name_set]

    if not cases:
        print("[错误] 未在数据根目录下找到任何包含 flowfield*/ 的 4D Flow case")
        return

    print(f"共找到 {len(cases)} 个 4D Flow case：")
    for c in cases:
        print(f"  - {c.name}")
    print()

    # 收集所有case的指标
    single_step_results = []
    multi_step_results = []

    # 逐个 case 测试
    for idx, case_dir in enumerate(cases, start=1):
        case_name = case_dir.name
        print("\n" + "=" * 80)
        print(f"[{idx}/{len(cases)}] Case: {case_name}")
        print("=" * 80)

        # 单步输出目录: single_step/<case_name>
        single_out = root_dir / "single_step" / case_name
        single_out.mkdir(parents=True, exist_ok=True)
        # 多步输出目录: multi_step/<case_name>
        multi_out = root_dir / "multi_step" / case_name
        multi_out.mkdir(parents=True, exist_ok=True)

        # 单步测试
        single_metrics = None
        try:
            print(f"\n>>> 单步测试: {case_name}")
            single_metrics = test_single_step(
                model_path=str(single_model_path),
                data_dir=str(case_dir),
                output_dir=str(single_out),
                device=args.device,
                viscosity=args.viscosity,
            )
            if single_metrics:
                single_step_results.append(single_metrics)
                print(f"  ✓ 单步测试完成")
        except Exception as e:
            print(f"[单步测试失败] Case {case_name}: {e}")
            import traceback
            traceback.print_exc()

        # 多步测试
        multi_metrics = None
        try:
            print(f"\n>>> 多步测试: {case_name}")
            multi_metrics = test_multi_step(
                model_path=str(multi_model_path),
                data_dir=str(case_dir),
                output_dir=str(multi_out),
                device=args.device,
                viscosity=args.viscosity,
            )
            if multi_metrics:
                multi_step_results.append(multi_metrics)
                print(f"  ✓ 多步测试完成")
        except Exception as e:
            print(f"[多步测试失败] Case {case_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("全部 case 测试完成，正在生成汇总结果...")
    print("=" * 80)

    # 生成汇总结果
    def write_summary(results, mode_name, output_file):
        """写入汇总结果到文件"""
        if not results:
            with open(output_file, 'w') as f:
                f.write(f"{mode_name}测试汇总\n")
                f.write("=" * 80 + "\n\n")
                f.write("没有可用的测试结果。\n")
            return

        def mean_std_str(values):
            """对有效数值计算 mean±std，返回可写文件的字符串"""
            vals = [v for v in values if not np.isnan(v)]
            if not vals:
                return "NAN"
            arr = np.array(vals, dtype=float)
            m, s = np.mean(arr), np.nanstd(arr) if len(arr) > 1 else 0.0
            if np.isnan(s):
                s = 0.0
            return f"{m:.6E} ± {s:.6E}"

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"{mode_name}测试汇总结果\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"测试case数量: {len(results)}\n\n")
            f.write("各Case详细指标（每个 case 为时间步上的均值）:\n")
            f.write("-" * 80 + "\n")
            for r in results:
                case_name = r.get('case_name', 'Unknown')
                f.write(f"\nCase: {case_name}\n")
                f.write(f"  RMSE (avg uvw): {r.get('rmse', np.nan):.6E}\n")
                f.write(f"  MAE  (avg uvw): {r.get('mae', np.nan):.6E}\n")
                f.write(f"  RMSE (u): {r.get('rmse_u', np.nan):.6E}\n")
                f.write(f"  RMSE (v): {r.get('rmse_v', np.nan):.6E}\n")
                f.write(f"  RMSE (w): {r.get('rmse_w', np.nan):.6E}\n")
                f.write(f"  RMSE (velocity): {r.get('rmse_vel', np.nan):.6E}\n")
                f.write(f"  NRMSE (u): {r.get('nrmse_u', np.nan):.6E}\n")
                f.write(f"  NRMSE (v): {r.get('nrmse_v', np.nan):.6E}\n")
                f.write(f"  NRMSE (w): {r.get('nrmse_w', np.nan):.6E}\n")
                f.write(f"  NRMSE (velocity): {r.get('nrmse_vel', np.nan):.6E}\n")
                f.write(f"  CC (u): {r.get('cc_u', np.nan):.6E}\n")
                f.write(f"  CC (v): {r.get('cc_v', np.nan):.6E}\n")
                f.write(f"  CC (w): {r.get('cc_w', np.nan):.6E}\n")
                f.write(f"  CC (velocity): {r.get('cc_vel', np.nan):.6E}\n")

            # 所有 Case 平均指标：mean±std（跨 case）
            f.write("\n" + "=" * 80 + "\n")
            f.write("所有Case平均指标 (mean ± std，跨 case):\n")
            f.write("-" * 80 + "\n")
            for key, label in [
                ('rmse', 'RMSE (avg uvw)'),
                ('mae', 'MAE  (avg uvw)'),
                ('rmse_u', 'RMSE (u)'),
                ('rmse_v', 'RMSE (v)'),
                ('rmse_w', 'RMSE (w)'),
                ('rmse_vel', 'RMSE (velocity)'),
                ('nrmse_u', 'NRMSE (u)'),
                ('nrmse_v', 'NRMSE (v)'),
                ('nrmse_w', 'NRMSE (w)'),
                ('nrmse_vel', 'NRMSE (velocity)'),
                ('cc_u', 'CC (u)'),
                ('cc_v', 'CC (v)'),
                ('cc_w', 'CC (w)'),
                ('cc_vel', 'CC (velocity)'),
            ]:
                vals = [r[key] for r in results if key in r and not np.isnan(r[key])]
                f.write(f"  {label}: {mean_std_str(vals)}\n")

    # 写入单步汇总
    single_summary_file = root_dir / "single_step" / "summary_all_cases.txt"
    write_summary(single_step_results, "单步", single_summary_file)
    print(f"单步汇总结果已保存: {single_summary_file}")

    # 写入多步汇总
    multi_summary_file = root_dir / "multi_step" / "summary_all_cases.txt"
    write_summary(multi_step_results, "多步", multi_summary_file)
    print(f"多步汇总结果已保存: {multi_summary_file}")

    print("\n全部测试和汇总完成！")


if __name__ == "__main__":
    main()


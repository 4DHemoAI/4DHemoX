#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从各 case 下最新的 metrics_test_meanstd_*.txt 汇总成一份 summary 文件。
不依赖 run_tests_all_cases 的返回值，只读已有文件。
支持 single_step 或 multi_step，通过 --mode 指定，结果写入该 mode 目录下的新文件。
"""

import re
import numpy as np
from pathlib import Path


def parse_metrics_meanstd_line(line):
    """
    解析一行 "U    0.08±0.09  0.09±0.10  ..." 得到变量名和 7 列 mean±std。
    列顺序: RMSE, nRMSE, VRMSE, ME, CC, R2, MAE
    返回 (var_name, dict of metric -> (mean, std))
    """
    parts = line.split()
    if not parts:
        return None, None
    var = parts[0]
    if var not in ('U', 'V', 'W', 'VELOCITY'):
        return None, None
    metrics = ['RMSE', 'nRMSE', 'VRMSE', 'ME', 'CC', 'R2', 'MAE']
    values = {}
    for i, token in enumerate(parts[1:8]):
        if i >= len(metrics):
            break
        m = re.match(r'([\d.-]+)±([\d.-]+)', token)
        if m:
            mean, std = float(m.group(1)), float(m.group(2))
            values[metrics[i]] = (mean, std)
    return var, values if len(values) == 7 else None


def read_latest_metrics_file(case_dir):
    """
    在 case_dir 下找最新的 metrics_test_meanstd_*.txt，解析返回
    { 'U': { 'RMSE': (mean, std), ... }, 'V': ..., 'W': ..., 'VELOCITY': ... }
    """
    files = list(Path(case_dir).glob('metrics_test_meanstd_*.txt'))
    if not files:
        return None
    # 按文件名中时间戳排序，取最新
    def sort_key(p):
        m = re.search(r'metrics_test_meanstd_(\d{8}_\d{6})', p.name)
        return m.group(1) if m else ''

    latest = sorted(files, key=sort_key)[-1]
    data = {}
    with open(latest, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip()
            var, values = parse_metrics_meanstd_line(line)
            if var and values:
                data[var] = values
    return data if len(data) == 4 else None


def metrics_to_summary_row(data):
    """从解析的 data (U,V,W,VELOCITY 各 7 列) 转成与 summary 一致的键值。只取 mean。"""
    if not data or set(data.keys()) != {'U', 'V', 'W', 'VELOCITY'}:
        return None
    u, v, w = data['U'], data['V'], data['W']
    vel = data['VELOCITY']
    rmse_u, rmse_v, rmse_w = u['RMSE'][0], v['RMSE'][0], w['RMSE'][0]
    mae_u, mae_v, mae_w = u['MAE'][0], v['MAE'][0], w['MAE'][0]
    return {
        'rmse': (rmse_u + rmse_v + rmse_w) / 3.0,
        'mae': (mae_u + mae_v + mae_w) / 3.0,
        'rmse_u': rmse_u, 'rmse_v': rmse_v, 'rmse_w': rmse_w,
        'rmse_vel': vel['RMSE'][0],
        'nrmse_u': u['nRMSE'][0], 'nrmse_v': v['nRMSE'][0], 'nrmse_w': w['nRMSE'][0],
        'nrmse_vel': vel['nRMSE'][0],
        'cc_u': u['CC'][0], 'cc_v': v['CC'][0], 'cc_w': w['CC'][0],
        'cc_vel': vel['CC'][0],
    }


def mean_std_str(values):
    """对数值列表计算 mean±std 字符串"""
    vals = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "NAN"
    arr = np.array(vals, dtype=float)
    m, s = np.mean(arr), (np.nanstd(arr) if len(arr) > 1 else 0.0)
    if np.isnan(s):
        s = 0.0
    return f"{m:.6E} ± {s:.6E}"


def main():
    import argparse
    p = argparse.ArgumentParser(description='从各 case 最新 metrics_test_meanstd_*.txt 汇总')
    p.add_argument('--mode', choices=['single_step', 'multi_step'], default='multi_step',
                   help='汇总 single_step 或 multi_step 目录')
    p.add_argument('--output', type=str, default=None,
                   help='输出文件名，默认 mode 目录下 summary_from_metrics_files.txt')
    args = p.parse_args()

    root = Path(__file__).resolve().parent
    base_dir = root / args.mode
    if not base_dir.is_dir():
        print(f"目录不存在: {base_dir}")
        return

    # 所有 case 子目录（含 metrics_test_meanstd_*.txt 的）
    case_dirs = []
    for d in sorted(base_dir.iterdir()):
        if d.is_dir() and list(d.glob('metrics_test_meanstd_*.txt')):
            case_dirs.append(d)

    print(f"找到 {len(case_dirs)} 个 case（含 metrics_test_meanstd_*.txt）")
    results = []
    for case_dir in case_dirs:
        case_name = case_dir.name
        data = read_latest_metrics_file(case_dir)
        if data is None:
            print(f"  跳过（解析失败）: {case_name}")
            continue
        row = metrics_to_summary_row(data)
        if row is None:
            print(f"  跳过（缺键）: {case_name}")
            continue
        row['case_name'] = case_name
        results.append(row)

    if not results:
        print("没有可汇总的结果")
        return

    out_path = Path(args.output) if args.output else (base_dir / 'summary_from_metrics_files.txt')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"{args.mode} 测试汇总（由各 case 最新 metrics_test_meanstd_*.txt 统计）\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"测试 case 数量: {len(results)}\n\n")
        f.write("各 Case 详细指标:\n")
        f.write("-" * 80 + "\n")
        for r in results:
            case_name = r['case_name']
            f.write(f"\nCase: {case_name}\n")
            f.write(f"  RMSE (avg uvw): {r['rmse']:.6E}\n")
            f.write(f"  MAE  (avg uvw): {r['mae']:.6E}\n")
            f.write(f"  RMSE (u): {r['rmse_u']:.6E}\n")
            f.write(f"  RMSE (v): {r['rmse_v']:.6E}\n")
            f.write(f"  RMSE (w): {r['rmse_w']:.6E}\n")
            f.write(f"  RMSE (velocity): {r['rmse_vel']:.6E}\n")
            f.write(f"  NRMSE (u): {r['nrmse_u']:.6E}\n")
            f.write(f"  NRMSE (v): {r['nrmse_v']:.6E}\n")
            f.write(f"  NRMSE (w): {r['nrmse_w']:.6E}\n")
            f.write(f"  NRMSE (velocity): {r['nrmse_vel']:.6E}\n")
            f.write(f"  CC (u): {r['cc_u']:.6E}\n")
            f.write(f"  CC (v): {r['cc_v']:.6E}\n")
            f.write(f"  CC (w): {r['cc_w']:.6E}\n")
            f.write(f"  CC (velocity): {r['cc_vel']:.6E}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("所有 Case 平均指标 (mean ± std，跨 case):\n")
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
            vals = [r[key] for r in results]
            f.write(f"  {label}: {mean_std_str(vals)}\n")

    print(f"汇总已写入: {out_path}")


if __name__ == '__main__':
    main()

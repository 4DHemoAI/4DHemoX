#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单步预测PINN测试脚本（4D Flow版本 - 无压力p）
输出格式: mean±std (按时间步计算指标后取均值和标准差)
"""

import os
import sys
import argparse
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import FourDFlowDataLoader
from model import ResNet_PINN_SingleStep


def compute_metrics_per_timestep(pred, true):
    """计算单个时间步的指标: RMSE, nRMSE, VRMSE, ME, CC, R², MAE"""
    pred = pred.flatten()
    true = true.flatten()
    
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    true_range = np.max(true) - np.min(true)
    nrmse = rmse / true_range if true_range > 1e-10 else 0.0
    true_std = np.std(true)
    vrmse = rmse / true_std if true_std > 1e-10 else 0.0
    me = np.mean(pred - true)
    cc = np.corrcoef(pred, true)[0, 1] if np.std(pred) > 1e-10 and np.std(true) > 1e-10 else np.nan
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else np.nan
    mae = np.mean(np.abs(pred - true))
    
    return {
        'RMSE': rmse, 'nRMSE': nrmse, 'VRMSE': vrmse,
        'ME': me, 'CC': cc, 'R2': r2, 'MAE': mae
    }


def load_model(model_path, device):
    """加载训练好的模型"""
    print(f"\n加载模型: {model_path}")
    # PyTorch 2.6 之后默认 weights_only=True，这里显式关闭以兼容旧 checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # 获取网络结构参数（与训练时保持一致）
    layers_list = checkpoint.get('layers_list', [9, 128, 128, 128, 128, 3])
    
    # 初始化模型（结构必须与训练时完全一致：in_layer + res_blocks + out_layer）
    model = ResNet_PINN_SingleStep(
        layers_list=layers_list,
        activation_name='Tanh',
        init_method='xavier_normal',
        last_act='Idn',
        use_norm=None
    ).to(device)
    
    # 直接加载原始 state_dict（键名与模型结构完全一致：in_layer/res_blocks/out_layer）
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    
    # 获取归一化参数
    norm_params = checkpoint.get('normalization_params', None)
    
    print(f"模型加载成功！")
    print(f"  网络结构: {layers_list}")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  训练损失: {checkpoint.get('loss', 'N/A'):.6f}")
    if norm_params:
        print(f"  归一化参数: 已加载")
    
    return model, norm_params


def test_single_step(model_path, data_dir, output_dir, device, viscosity=0.00345):
    """
    测试单步预测模型
    
    Args:
        model_path: 模型路径
        data_dir: 4D Flow数据目录（包含flowfield子目录）
        output_dir: 输出目录
        device: 设备
        viscosity: 粘度系数
    """
    print("\n" + "="*80)
    print("单步预测PINN测试（4D Flow数据）")
    print("="*80)
    
    # 设置设备
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 加载模型和归一化参数
    model, norm_params = load_model(model_path, device)
    
    # 加载4D Flow数据
    print(f"\n加载4D Flow数据: {data_dir}")
    loader = FourDFlowDataLoader(case_dir=data_dir)
    data = loader.load_time_series()
    
    # 数据信息
    time_values = data['time']  # [20] 0.00s - 0.95s
    coords = data['coords_fluid']  # [N, 3]
    velocities = data['fluid']['velocity']  # [N, 20, 3]
    inlet_velocities = data['inlet']['velocity']  # [20]
    
    n_nodes = coords.shape[0]
    n_timesteps = len(time_values)
    
    print(f"\n数据信息:")
    print(f"  节点数: {n_nodes}")
    print(f"  时间步数: {n_timesteps}")
    print(f"  时间范围: {time_values[0]:.2f}s - {time_values[-1]:.2f}s")
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 单步预测：从0.00s开始，预测0.05s-0.95s（共19步）
    print(f"\n开始单步预测...")
    print(f"  初始时间: {time_values[0]:.2f}s")
    print(f"  预测时间: {time_values[1]:.2f}s - {time_values[-1]:.2f}s (共{n_timesteps-1}步)")
    
    # 存储预测结果
    u_pred_all = np.zeros((n_nodes * (n_timesteps - 1),))
    v_pred_all = np.zeros((n_nodes * (n_timesteps - 1),))
    w_pred_all = np.zeros((n_nodes * (n_timesteps - 1),))
    
    # 存储真实值
    u_true_all = np.zeros((n_nodes * (n_timesteps - 1),))
    v_true_all = np.zeros((n_nodes * (n_timesteps - 1),))
    w_true_all = np.zeros((n_nodes * (n_timesteps - 1),))
    
    # 存储坐标和时间
    x_all = np.zeros((n_nodes * (n_timesteps - 1),))
    y_all = np.zeros((n_nodes * (n_timesteps - 1),))
    z_all = np.zeros((n_nodes * (n_timesteps - 1),))
    t_all = np.zeros((n_nodes * (n_timesteps - 1),))
    
    # 批处理大小
    batch_size = 10000
    
    # 对每个时间步进行预测
    for t_idx in range(n_timesteps - 1):
        t_curr = time_values[t_idx]
        t_next = time_values[t_idx + 1]
        
        if (t_idx + 1) % 5 == 0 or t_idx == 0:
            print(f"  预测步骤 {t_idx + 1}/{n_timesteps - 1}: {t_curr:.2f}s -> {t_next:.2f}s")
        
        # 准备输入数据（与训练时保持一致：使用 checkpoint 中的归一化参数）
        if norm_params:
            # 归一化坐标
            coords_norm = (coords - norm_params['coords_mean']) / (norm_params['coords_std'] + 1e-8)
            x = torch.FloatTensor(coords_norm[:, 0]).to(device).unsqueeze(-1)
            y = torch.FloatTensor(coords_norm[:, 1]).to(device).unsqueeze(-1)
            z = torch.FloatTensor(coords_norm[:, 2]).to(device).unsqueeze(-1)

            # 归一化速度（当前时刻）
            u_curr_raw = velocities[:, t_idx, 0]
            v_curr_raw = velocities[:, t_idx, 1]
            w_curr_raw = velocities[:, t_idx, 2]
            u_curr = torch.FloatTensor((u_curr_raw - norm_params['u_mean']) / (norm_params['u_std'] + 1e-8)).to(device).unsqueeze(-1)
            v_curr = torch.FloatTensor((v_curr_raw - norm_params['v_mean']) / (norm_params['v_std'] + 1e-8)).to(device).unsqueeze(-1)
            w_curr = torch.FloatTensor((w_curr_raw - norm_params['w_mean']) / (norm_params['w_std'] + 1e-8)).to(device).unsqueeze(-1)
        else:
            # 没有归一化参数时，退化为直接使用原始数据
            x = torch.FloatTensor(coords[:, 0]).to(device).unsqueeze(-1)
            y = torch.FloatTensor(coords[:, 1]).to(device).unsqueeze(-1)
            z = torch.FloatTensor(coords[:, 2]).to(device).unsqueeze(-1)
            u_curr = torch.FloatTensor(velocities[:, t_idx, 0]).to(device).unsqueeze(-1)
            v_curr = torch.FloatTensor(velocities[:, t_idx, 1]).to(device).unsqueeze(-1)
            w_curr = torch.FloatTensor(velocities[:, t_idx, 2]).to(device).unsqueeze(-1)
        
        t = torch.full((n_nodes, 1), t_curr, dtype=torch.float32).to(device)
        visc = torch.full((n_nodes, 1), viscosity, dtype=torch.float32).to(device)
        inlet = torch.full((n_nodes, 1), inlet_velocities[t_idx], dtype=torch.float32).to(device)
        
        # 批处理预测
        u_pred = np.zeros(n_nodes)
        v_pred = np.zeros(n_nodes)
        w_pred = np.zeros(n_nodes)
        
        with torch.no_grad():
            for batch_start in range(0, n_nodes, batch_size):
                batch_end = min(batch_start + batch_size, n_nodes)
                
                u_pred_batch, v_pred_batch, w_pred_batch = model(
                    x[batch_start:batch_end],
                    y[batch_start:batch_end],
                    z[batch_start:batch_end],
                    t[batch_start:batch_end],
                    u_curr[batch_start:batch_end],
                    v_curr[batch_start:batch_end],
                    w_curr[batch_start:batch_end],
                    visc[batch_start:batch_end],
                    inlet[batch_start:batch_end]
                )
                
                # 提取结果
                if isinstance(u_pred_batch, (list, tuple)):
                    u_pred_batch = u_pred_batch[0]
                    v_pred_batch = v_pred_batch[0]
                    w_pred_batch = w_pred_batch[0]
                
                # 提取并（如有需要）反归一化预测结果
                u_pred_batch_np = u_pred_batch.cpu().numpy().flatten()
                v_pred_batch_np = v_pred_batch.cpu().numpy().flatten()
                w_pred_batch_np = w_pred_batch.cpu().numpy().flatten()

                if norm_params:
                    u_pred[batch_start:batch_end] = u_pred_batch_np * norm_params['u_std'] + norm_params['u_mean']
                    v_pred[batch_start:batch_end] = v_pred_batch_np * norm_params['v_std'] + norm_params['v_mean']
                    w_pred[batch_start:batch_end] = w_pred_batch_np * norm_params['w_std'] + norm_params['w_mean']
                else:
                    u_pred[batch_start:batch_end] = u_pred_batch_np
                    v_pred[batch_start:batch_end] = v_pred_batch_np
                    w_pred[batch_start:batch_end] = w_pred_batch_np
        
        # 存储结果
        start_idx = t_idx * n_nodes
        end_idx = (t_idx + 1) * n_nodes
        
        u_pred_all[start_idx:end_idx] = u_pred
        v_pred_all[start_idx:end_idx] = v_pred
        w_pred_all[start_idx:end_idx] = w_pred
        
        u_true_all[start_idx:end_idx] = velocities[:, t_idx + 1, 0]
        v_true_all[start_idx:end_idx] = velocities[:, t_idx + 1, 1]
        w_true_all[start_idx:end_idx] = velocities[:, t_idx + 1, 2]
        
        x_all[start_idx:end_idx] = coords[:, 0]
        y_all[start_idx:end_idx] = coords[:, 1]
        z_all[start_idx:end_idx] = coords[:, 2]
        t_all[start_idx:end_idx] = t_next
    
    # 保存结果（每个时间步一个CSV文件）
    print(f"\n保存预测结果到: {output_dir}")
    
    for t_idx in range(n_timesteps - 1):
        t_next = time_values[t_idx + 1]
        start_idx = t_idx * n_nodes
        end_idx = (t_idx + 1) * n_nodes
        
        # 提取该时间步的数据
        u_pred_step = u_pred_all[start_idx:end_idx]
        v_pred_step = v_pred_all[start_idx:end_idx]
        w_pred_step = w_pred_all[start_idx:end_idx]
        u_true_step = u_true_all[start_idx:end_idx]
        v_true_step = v_true_all[start_idx:end_idx]
        w_true_step = w_true_all[start_idx:end_idx]
        
        # 计算速度大小
        velocity_magnitude_pred = np.sqrt(u_pred_step**2 + v_pred_step**2 + w_pred_step**2)
        velocity_magnitude_true = np.sqrt(u_true_step**2 + v_true_step**2 + w_true_step**2)
        
        # 创建DataFrame（只保存预测值，不保存真值，与非4D Flow格式一致）
        results_df = pd.DataFrame({
            'nodenumber': np.arange(1, n_nodes + 1),
            'x-coordinate': coords[:, 0],
            'y-coordinate': coords[:, 1],
            'z-coordinate': coords[:, 2],
            'velocity-magnitude': velocity_magnitude_pred,
            'x-velocity': u_pred_step,
            'y-velocity': v_pred_step,
            'z-velocity': w_pred_step,
        })
        
        # 保存为CSV
        csv_file = output_dir / f'predictions_{t_next:.2f}s.csv'
        results_df.to_csv(csv_file, index=False, float_format='%.9E')
        
        if (t_idx + 1) % 5 == 0 or t_idx == 0:
            print(f"  ✓ 时间 {t_next:.2f}s 已保存: {csv_file}")
    
    # 计算评估指标（按时间步，然后取 mean±std）
    print(f"\n计算评估指标（按时间步，输出 mean±std）...")
    
    timestep_metrics = {var: {m: [] for m in ['RMSE', 'nRMSE', 'VRMSE', 'ME', 'CC', 'R2', 'MAE']}
                        for var in ['U', 'V', 'W', 'VELOCITY']}
    
    for t_idx in range(n_timesteps - 1):
        start_idx = t_idx * n_nodes
        end_idx = (t_idx + 1) * n_nodes
        
        u_pred_t = u_pred_all[start_idx:end_idx]
        v_pred_t = v_pred_all[start_idx:end_idx]
        w_pred_t = w_pred_all[start_idx:end_idx]
        u_true_t = u_true_all[start_idx:end_idx]
        v_true_t = v_true_all[start_idx:end_idx]
        w_true_t = w_true_all[start_idx:end_idx]
        
        vel_pred_t = np.sqrt(u_pred_t**2 + v_pred_t**2 + w_pred_t**2)
        vel_true_t = np.sqrt(u_true_t**2 + v_true_t**2 + w_true_t**2)
        
        for var, pred, true in [('U', u_pred_t, u_true_t), ('V', v_pred_t, v_true_t),
                                 ('W', w_pred_t, w_true_t), ('VELOCITY', vel_pred_t, vel_true_t)]:
            m = compute_metrics_per_timestep(pred, true)
            for k, v in m.items():
                if not np.isnan(v):
                    timestep_metrics[var][k].append(v)
    
    # 计算 mean 和 std
    final_metrics = {}
    for var in ['U', 'V', 'W', 'VELOCITY']:
        final_metrics[var] = {}
        for m in ['RMSE', 'nRMSE', 'VRMSE', 'ME', 'CC', 'R2', 'MAE']:
            vals = np.array(timestep_metrics[var][m])
            vals = vals[~np.isnan(vals)] if len(vals) > 0 else np.array([np.nan])
            final_metrics[var][m] = {'mean': float(np.nanmean(vals)), 'std': float(np.nanstd(vals) if len(vals) > 1 else 0)}
    
    # 打印并保存 mean±std 格式
    print(f"\n评估指标（mean±std，按时间步统计）：")
    print(f"{'Variable':<12} {'RMSE':<22} {'nRMSE':<22} {'VRMSE':<22} {'ME':<22} {'CC':<22} {'R²':<22} {'MAE':<22}")
    print("-" * 180)
    
    metrics_file = output_dir / 'metrics.txt'
    metrics_meanstd_file = output_dir / f'metrics_test_meanstd_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
    
    with open(metrics_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("单步预测评估指标 - mean±std 格式\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"数据: {data_dir}\n")
        f.write(f"节点数: {n_nodes}, 时间步数: {n_timesteps - 1}\n\n")
        f.write(f"{'Variable':<12} {'RMSE':<22} {'nRMSE':<22} {'VRMSE':<22} {'ME':<22} {'CC':<22} {'R²':<22} {'MAE':<22}\n")
        f.write("-" * 180 + "\n")
    
    for var in ['U', 'V', 'W', 'VELOCITY']:
        fm = final_metrics[var]
        line = f"{var:<12} "
        for m in ['RMSE', 'nRMSE', 'VRMSE', 'ME', 'CC', 'R2', 'MAE']:
            mean, std = fm[m]['mean'], fm[m]['std']
            line += f"{mean:.6f}±{std:.6f}  "
        print(line)
        with open(metrics_file, 'a') as f:
            f.write(line + "\n")
    
    # 详细指标
    with open(metrics_file, 'a') as f:
        f.write("\n" + "=" * 100 + "\n\n")
        for var in ['U', 'V', 'W', 'VELOCITY']:
            f.write(f"{var} 详细指标:\n")
            for m in ['RMSE', 'nRMSE', 'VRMSE', 'ME', 'CC', 'R2', 'MAE']:
                mean, std = final_metrics[var][m]['mean'], final_metrics[var][m]['std']
                f.write(f"  {m:<6}: {mean:.6f} ± {std:.6f}\n")
            f.write("\n")
    
    # 复制到带时间戳的 meanstd 文件
    import shutil
    shutil.copy(metrics_file, metrics_meanstd_file)
    
    print(f"\n测试完成！")
    print(f"结果保存在: {output_dir}")
    print(f"  metrics.txt")
    print(f"  {metrics_meanstd_file.name}")
    
    # 返回指标字典（与 run_tests_all_cases.py 汇总一致：含 velocity 及 avg uvw）
    fm = final_metrics
    rmse_u, rmse_v, rmse_w = fm['U']['RMSE']['mean'], fm['V']['RMSE']['mean'], fm['W']['RMSE']['mean']
    mae_u, mae_v, mae_w = fm['U']['MAE']['mean'], fm['V']['MAE']['mean'], fm['W']['MAE']['mean']
    return {
        'case_name': Path(data_dir).name,
        'rmse': (rmse_u + rmse_v + rmse_w) / 3.0,
        'mae': (mae_u + mae_v + mae_w) / 3.0,
        'mse_u': rmse_u ** 2,
        'mse_v': rmse_v ** 2,
        'mse_w': rmse_w ** 2,
        'rmse_u': rmse_u,
        'rmse_v': rmse_v,
        'rmse_w': rmse_w,
        'rmse_vel': fm['VELOCITY']['RMSE']['mean'],
        'nrmse_u': fm['U']['nRMSE']['mean'],
        'nrmse_v': fm['V']['nRMSE']['mean'],
        'nrmse_w': fm['W']['nRMSE']['mean'],
        'nrmse_vel': fm['VELOCITY']['nRMSE']['mean'],
        'cc_u': fm['U']['CC']['mean'],
        'cc_v': fm['V']['CC']['mean'],
        'cc_w': fm['W']['CC']['mean'],
        'cc_vel': fm['VELOCITY']['CC']['mean'],
    }


def main():
    parser = argparse.ArgumentParser(description='测试单步预测PINN模型（4D Flow数据）')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--data_dir', type=str, required=True, help='4D Flow数据目录（包含flowfield子目录）')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--device', type=str, default='cuda:0', help='设备 (cuda:0, cuda:1, etc.)')
    parser.add_argument('--viscosity', type=float, default=0.00345, help='粘度系数')
    
    args = parser.parse_args()
    test_single_step(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        viscosity=args.viscosity
    )


if __name__ == '__main__':
    main()

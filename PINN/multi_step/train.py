#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多步预测PINN训练脚本（4D Flow版本 - 无压力p）
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import time

# 尝试导入tensorboard，如果不可用则设为None
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False
    print("警告: tensorboard未安装，将跳过日志记录功能")

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import RawDataLoader
from loss import AutoLoss
from non_autoregressive_model import NonAutoregressivePINN


def load_training_data(viscosity=0.00345, n_samples=2000):
    """
    从多个部位加载训练数据（多步预测）
    
    Returns:
        samples: List of dict, 每个dict包含一个训练样本
    """
    print("\n" + "="*80)
    print("加载训练数据")
    print("="*80)
    
    # 定义要加载的部位
    sites = [
        ('LCCA', '0.00345'),
        ('RCCA', '0.00345'),
        ('LECA', '0.00345'),
        ('RECA', '0.00345'),
        ('VA', '0.00345'),
        ('LICA', ''),  # ICA没有viscosity目录
        ('RICA', ''),
    ]
    
    # 获取所有可用的case
    all_cases = []
    base_path = "/data1/raw_data"
    fluid_data_path = "/data1/FluidData"
    
    for site, visc in sites:
        if site in ['LICA', 'RICA']:
            site_path = Path(fluid_data_path) / site
        else:
            site_path = Path(base_path) / visc / site
        
        if site_path.exists():
            cases = [d.name for d in site_path.iterdir() if d.is_dir()]
            for case_id in cases:
                all_cases.append((site, visc, case_id))
                print(f"  找到: {site}/{case_id}")
        else:
            print(f"  跳过（不存在）: {site_path}")
    
    print(f"\n总共找到 {len(all_cases)} 个案例")
    
    # 加载数据并创建训练样本
    samples = []
    time_start = 0.05
    time_end = 7.95  # 多步预测使用较短的时间范围
    time_step = 0.05
    
    for site, visc, case_id in all_cases:
        try:
            print(f"\n加载 {site}/{case_id}...")
            loader = RawDataLoader(viscosity=visc, site=site, case_id=case_id)
            data = loader.load_time_series(time_start=time_start, time_end=time_end, time_step=time_step)
            
            # 创建训练样本（多步预测：从t_init预测t_target）
            n_timesteps = len(data['time'])
            coords = data['coords_fluid']
            velocities = data['fluid']['velocity']  # [N, T, 3]
            inlet_velocities = data['inlet']['velocity']  # [M, T, 3]
            
            # 计算入口速度大小（取所有入口节点的最大速度）
            inlet_vel_magnitude = np.max(np.linalg.norm(inlet_velocities, axis=2), axis=0)  # [T]
            
            n_nodes = coords.shape[0]
            
            # FPS采样（所有时间步使用相同的采样点）
            if n_samples < n_nodes:
                indices = np.random.choice(n_nodes, n_samples, replace=False)
            else:
                indices = np.arange(n_nodes)
            
            # 创建样本：从初始时间步预测未来1-4步
            for t_init_idx in range(n_timesteps - 4):  # 至少需要4步才能预测4步
                t_init = data['time'][t_init_idx]
                
                # 预测未来1-4步
                for step in range(1, 5):  # 预测1-4步
                    t_target_idx = t_init_idx + step
                    if t_target_idx >= n_timesteps:
                        break
                    
                    t_target = data['time'][t_target_idx]
                    
                    # 为每个采样点创建样本
                    for idx in indices:
                        sample = {
                            'x': coords[idx, 0],
                            'y': coords[idx, 1],
                            'z': coords[idx, 2],
                            't_init': t_init,
                            'u_init': velocities[idx, t_init_idx, 0],
                            'v_init': velocities[idx, t_init_idx, 1],
                            'w_init': velocities[idx, t_init_idx, 2],
                            't_target': t_target,
                            'u_target': velocities[idx, t_target_idx, 0],
                            'v_target': velocities[idx, t_target_idx, 1],
                            'w_target': velocities[idx, t_target_idx, 2],
                            'viscosity': float(loader.viscosity) if loader.viscosity else 0.00345,
                            'inlet_init': inlet_vel_magnitude[t_init_idx],
                            'inlet_target': inlet_vel_magnitude[t_target_idx],
                        }
                        samples.append(sample)
            
            print(f"  已添加样本数: {len(samples) - sum(len(s) for s in [samples]) if samples else 0}")
            
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n总共创建 {len(samples)} 个训练样本")
    return samples


def train(args):
    """训练函数"""
    print("\n" + "="*80)
    print("开始训练多步预测PINN模型")
    print("="*80)
    print(f"参数:")
    print(f"  viscosity: {args.viscosity}")
    print(f"  epochs: {args.epochs}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  lr: {args.lr}")
    print(f"  lambda_data: {args.lambda_data}")
    print(f"  lambda_physics: {args.lambda_physics}")
    print(f"  device: {args.device}")
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 创建输出目录
    output_dir = Path(__file__).parent / 'models'
    output_dir.mkdir(exist_ok=True)
    
    # 创建tensorboard writer（如果可用）
    if TENSORBOARD_AVAILABLE:
        log_dir = output_dir / 'logs'
        writer = SummaryWriter(log_dir=str(log_dir))
    else:
        writer = None
    
    # 加载训练数据
    samples = load_training_data(viscosity=args.viscosity, n_samples=2000)
    
    if len(samples) == 0:
        print("错误: 没有加载到任何训练数据！")
        return
    
    print(f"\n训练样本数: {len(samples)}")
    
    # 初始化模型
    print("\n初始化模型...")
    layers_list = [256, 256, 256, 256, 256, 256]  # 6层，每层256个神经元
    model = NonAutoregressivePINN(
        layers_list=layers_list,
        activation_name='Tanh',
        init_method='xavier_normal',
        last_act='Idn',
        use_norm=None,
        time_encoding_dim=64,
        time_encoding_max_steps=20
    ).to(device)
    
    # 初始化优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # 初始化损失函数
    loss_fn = AutoLoss(density=1060.0, lambda_data=args.lambda_data, lambda_physics=args.lambda_physics)
    
    # 训练循环
    print("\n开始训练...")
    print(f"总样本数: {len(samples)}")
    print(f"批处理大小: {args.batch_size}")
    print(f"每个epoch的批次数: {len(samples) // args.batch_size}")
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        # 打乱样本
        np.random.shuffle(samples)
        
        total_loss = 0.0
        total_data_loss = 0.0
        total_physics_loss = 0.0
        n_batches = 0
        
        # 批处理训练
        for batch_start in range(0, len(samples), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(samples))
            batch_samples = samples[batch_start:batch_end]
            
            # 准备批处理数据
            # 注意：x, y, z, t_target 需要 requires_grad=True 用于计算物理损失的梯度
            x = torch.FloatTensor([s['x'] for s in batch_samples]).to(device).unsqueeze(-1).requires_grad_(True)
            y = torch.FloatTensor([s['y'] for s in batch_samples]).to(device).unsqueeze(-1).requires_grad_(True)
            z = torch.FloatTensor([s['z'] for s in batch_samples]).to(device).unsqueeze(-1).requires_grad_(True)
            t_init = torch.FloatTensor([s['t_init'] for s in batch_samples]).to(device).unsqueeze(-1)
            u_init = torch.FloatTensor([s['u_init'] for s in batch_samples]).to(device).unsqueeze(-1)
            v_init = torch.FloatTensor([s['v_init'] for s in batch_samples]).to(device).unsqueeze(-1)
            w_init = torch.FloatTensor([s['w_init'] for s in batch_samples]).to(device).unsqueeze(-1)
            t_target = torch.FloatTensor([s['t_target'] for s in batch_samples]).to(device).unsqueeze(-1).requires_grad_(True)
            u_target = torch.FloatTensor([s['u_target'] for s in batch_samples]).to(device).unsqueeze(-1)
            v_target = torch.FloatTensor([s['v_target'] for s in batch_samples]).to(device).unsqueeze(-1)
            w_target = torch.FloatTensor([s['w_target'] for s in batch_samples]).to(device).unsqueeze(-1)
            visc = torch.FloatTensor([s['viscosity'] for s in batch_samples]).to(device).unsqueeze(-1)
            inlet_init = torch.FloatTensor([s['inlet_init'] for s in batch_samples]).to(device).unsqueeze(-1)
            inlet_target = torch.FloatTensor([s['inlet_target'] for s in batch_samples]).to(device).unsqueeze(-1)
            
            # 确保所有输入都是 [N, 1] 形状
            x = x.unsqueeze(-1) if x.dim() == 1 else x
            y = y.unsqueeze(-1) if y.dim() == 1 else y
            z = z.unsqueeze(-1) if z.dim() == 1 else z
            t_init = t_init.unsqueeze(-1) if t_init.dim() == 1 else t_init
            u_init = u_init.unsqueeze(-1) if u_init.dim() == 1 else u_init
            v_init = v_init.unsqueeze(-1) if v_init.dim() == 1 else v_init
            w_init = w_init.unsqueeze(-1) if w_init.dim() == 1 else w_init
            t_target = t_target.unsqueeze(-1) if t_target.dim() == 1 else t_target
            visc = visc.unsqueeze(-1) if visc.dim() == 1 else visc
            inlet_init = inlet_init.unsqueeze(-1) if inlet_init.dim() == 1 else inlet_init
            inlet_target = inlet_target.unsqueeze(-1) if inlet_target.dim() == 1 else inlet_target
            
            # 前向传播
            optimizer.zero_grad()
            
            u_pred, v_pred, w_pred = model(
                x, y, z, t_init, u_init, v_init, w_init, visc, inlet_init, t_target, inlet_target
            )
            
            # 模型返回的是tensor_split的结果，需要提取
            if isinstance(u_pred, (list, tuple)):
                u_pred = u_pred[0]
                v_pred = v_pred[0]
                w_pred = w_pred[0]
            
            # 计算损失
            total_loss_batch, data_loss, physics_loss = loss_fn.stpe_loss(
                viscosity=args.viscosity,
                x=x, y=y, z=z, t=t_target,  # 使用目标时间计算物理损失
                u_truth=u_target, v_truth=v_target, w_truth=w_target,
                u_pred=u_pred, v_pred=v_pred, w_pred=w_pred,
                writer=writer if batch_start == 0 else None,
                step=epoch * (len(samples) // args.batch_size) + n_batches
            )
            
            # 反向传播
            total_loss_batch.backward()
            optimizer.step()
            
            # 累积损失
            total_loss += total_loss_batch.item()
            total_data_loss += data_loss.item()
            if physics_loss is not None:
                total_physics_loss += physics_loss.item()
            n_batches += 1
            
            # 清理显存
            if (batch_start // args.batch_size) % 10 == 0:
                torch.cuda.empty_cache()
        
        # 计算平均损失
        avg_loss = total_loss / n_batches
        avg_data_loss = total_data_loss / n_batches
        avg_physics_loss = total_physics_loss / n_batches if args.lambda_physics > 0 else 0.0
        
        epoch_time = time.time() - epoch_start_time
        
        # 打印进度
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{args.epochs} | "
                  f"Loss: {avg_loss:.6f} | "
                  f"Data: {avg_data_loss:.6f} | "
                  f"Physics: {avg_physics_loss:.6f} | "
                  f"Time: {epoch_time:.2f}s")
        
        # 记录到tensorboard（如果可用）
        if writer is not None:
            writer.add_scalar('Loss/Total', avg_loss, epoch)
            writer.add_scalar('Loss/Data', avg_data_loss, epoch)
            if args.lambda_physics > 0:
                writer.add_scalar('Loss/Physics', avg_physics_loss, epoch)
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'layers_list': layers_list,
                'time_encoding_dim': 64,
                'time_encoding_max_steps': 20,
            }, output_dir / 'model_best.pth')
        
        # 定期保存检查点
        if (epoch + 1) % 100 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'layers_list': layers_list,
                'time_encoding_dim': 64,
                'time_encoding_max_steps': 20,
            }, output_dir / f'model_epoch_{epoch+1}.pth')
    
    # 保存最终模型
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
        'layers_list': layers_list,
        'time_encoding_dim': 64,
        'time_encoding_max_steps': 20,
    }, output_dir / 'model_final.pth')
    
    print(f"\n训练完成！")
    print(f"最佳损失: {best_loss:.6f}")
    print(f"模型保存在: {output_dir}")
    if writer is not None:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description='训练多步预测PINN模型')
    parser.add_argument('--viscosity', type=float, default=0.00345, help='粘度系数')
    parser.add_argument('--epochs', type=int, default=5000, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=5000, help='批处理大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--lambda_data', type=float, default=1.0, help='数据损失权重')
    parser.add_argument('--lambda_physics', type=float, default=0.1, help='物理损失权重')
    parser.add_argument('--device', type=str, default='cuda:0', help='设备 (cuda:0, cuda:1, etc.)')
    
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()

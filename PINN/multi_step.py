#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
非自回归PINN多步预测模型
Non-Autoregressive Multi-Step Prediction Model
"""

import torch
import torch.nn as nn
import numpy as np


class PositionalEncoding(nn.Module):
    """位置编码（用于时间步编码）"""
    
    def __init__(self, d_model: int = 64, max_steps: int = 20):
        super().__init__()
        self.d_model = d_model
        
        # 创建位置编码矩阵
        position = torch.arange(max_steps).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-np.log(10000.0) / d_model))
        
        pe = torch.zeros(max_steps, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, relative_times: torch.Tensor) -> torch.Tensor:
        """
        Args:
            relative_times: [batch_size] 相对时间（相对于输入时刻）
        
        Returns:
            编码: [batch_size, d_model]
        """
        # 将相对时间转换为步数索引（假设dt=0.05s）
        steps = (relative_times / 0.05).long()
        steps = torch.clamp(steps, 0, self.pe.size(0) - 1)
        
        return self.pe[steps]


class NonAutoregressivePINN(nn.Module):
    """
    非自回归PINN模型
    
    输入:
        - 初始状态: [x, y, z, t_init, u_init, v_init, w_init, p_init, viscosity, inlet_vel] (10维)
        - 目标时间: t_target (1维) + 位置编码
    
    输出:
        - 目标状态: [u, v, w, p] (4维)
    
    特点:
        - 一次性预测所有目标时间步
        - 使用时间位置编码
        - 残差连接
    """
    
    def __init__(self,
                 layers_list=[128, 256, 256, 256, 256, 256, 256, 128],
                 activation_name='Tanh',
                 time_encoding_dim=64):
        super().__init__()
        
        # 输入维度: 10 (初始状态) + 1 (目标时间) + time_encoding_dim
        input_dim = 10 + 1 + time_encoding_dim
        output_dim = 4  # u, v, w, p
        
        self.time_encoding_dim = time_encoding_dim
        self.time_encoder = PositionalEncoding(d_model=time_encoding_dim, max_steps=20)
        
        # 激活函数
        if activation_name == 'Tanh':
            self.activation = nn.Tanh()
        elif activation_name == 'ReLU':
            self.activation = nn.ReLU()
        elif activation_name == 'GELU':
            self.activation = nn.GELU()
        else:
            self.activation = nn.Tanh()
        
        # 构建网络
        self.layers = nn.ModuleList()
        
        # 输入层
        self.layers.append(nn.Linear(input_dim, layers_list[0]))
        
        # 隐藏层
        for i in range(len(layers_list) - 1):
            self.layers.append(nn.Linear(layers_list[i], layers_list[i+1]))
        
        # 输出层
        self.layers.append(nn.Linear(layers_list[-1], output_dim))
        
        # 残差连接（从初始状态到输出）
        self.use_residual = True
        
        # 初始化
        self._initialize_weights()
        
        print(f"\n{'='*80}")
        print("非自回归PINN模型")
        print(f"{'='*80}")
        print(f"输入维度: {input_dim} (10初始状态 + 1目标时间 + {time_encoding_dim}位置编码)")
        print(f"输出维度: {output_dim} (u, v, w, p)")
        print(f"网络结构: {[input_dim] + layers_list + [output_dim]}")
        print(f"激活函数: {activation_name}")
        print(f"残差连接: {self.use_residual}")
        
        # 统计参数量
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"总参数量: {n_params:,}")
        print(f"{'='*80}")
    
    def _initialize_weights(self):
        """Xavier初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, 
                x, y, z, t_init, u_init, v_init, w_init, p_init, 
                viscosity, inlet_init,
                t_target, inlet_target):
        """
        前向传播
        
        Args:
            初始状态 (所有输入都是 [batch_size, 1]):
                x, y, z: 空间坐标
                t_init: 初始时间
                u_init, v_init, w_init, p_init: 初始物理场
                viscosity: 粘度
                inlet_init: 初始入口速度
            
            目标状态:
                t_target: [batch_size, 1] 目标时间
                inlet_target: [batch_size, 1] 目标入口速度
        
        Returns:
            u, v, w, p: [batch_size, 1] 预测的物理场
        """
        batch_size = x.size(0)
        
        # 计算相对时间
        relative_time = t_target - t_init  # [batch_size, 1]
        
        # 时间位置编码
        time_encoding = self.time_encoder(relative_time.squeeze())  # [batch_size, time_encoding_dim]
        
        # 拼接输入特征
        # [x, y, z, t_init, u_init, v_init, w_init, p_init, viscosity, inlet_init, relative_time, time_encoding]
        features = torch.cat([
            x, y, z, t_init, u_init, v_init, w_init, p_init, viscosity, inlet_init,
            relative_time, time_encoding
        ], dim=1)  # [batch_size, input_dim]
        
        # 前向传播
        h = features
        for i, layer in enumerate(self.layers[:-1]):
            h = layer(h)
            h = self.activation(h)
        
        # 输出层
        output = self.layers[-1](h)  # [batch_size, 4]
        
        u_pred = output[:, 0:1]
        v_pred = output[:, 1:2]
        w_pred = output[:, 2:3]
        p_pred = output[:, 3:4]
        
        # 残差连接（可选）
        if self.use_residual:
            u_pred = u_pred + u_init
            v_pred = v_pred + v_init
            w_pred = w_pred + w_init
            p_pred = p_pred + p_init
        
        return u_pred, v_pred, w_pred, p_pred
    
    def predict_sequence(self,
                        x, y, z, t_init, u_init, v_init, w_init, p_init,
                        viscosity, inlet_init,
                        target_times, inlet_targets):
        """
        预测整个时间序列
        
        Args:
            初始状态: [n_nodes, 1]
            target_times: [n_steps] 目标时间列表
            inlet_targets: [n_steps] 目标入口速度列表
        
        Returns:
            predictions: [n_steps, n_nodes, 4] 所有时间步的预测
        """
        n_nodes = x.size(0)
        n_steps = len(target_times)
        
        # 存储所有预测
        u_all, v_all, w_all, p_all = [], [], [], []
        
        for step_idx in range(n_steps):
            # 准备该时间步的输入
            t_target = torch.full_like(t_init, target_times[step_idx])
            inlet_target = torch.full_like(inlet_init, inlet_targets[step_idx])
            
            # 预测
            u_pred, v_pred, w_pred, p_pred = self.forward(
                x, y, z, t_init, u_init, v_init, w_init, p_init,
                viscosity, inlet_init,
                t_target, inlet_target
            )
            
            u_all.append(u_pred)
            v_all.append(v_pred)
            w_all.append(w_pred)
            p_all.append(p_pred)
        
        # 堆叠: [n_steps, n_nodes, 1]
        u_all = torch.stack(u_all, dim=0)
        v_all = torch.stack(v_all, dim=0)
        w_all = torch.stack(w_all, dim=0)
        p_all = torch.stack(p_all, dim=0)
        
        return u_all, v_all, w_all, p_all


def compute_gradients(output, input_var):
    """计算梯度（用于物理损失）"""
    if output is None or input_var is None:
        return torch.zeros_like(input_var) if input_var is not None else None
    
    grad_outputs = torch.ones_like(output)
    grad = torch.autograd.grad(
        outputs=output,
        inputs=input_var,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        allow_unused=True
    )[0]
    
    if grad is None:
        return torch.zeros_like(input_var)
    
    return grad


def compute_ns_residual(x, y, z, t, u, v, w, p, viscosity, density):
    """
    计算Navier-Stokes方程残差
    
    连续性方程: ∂u/∂x + ∂v/∂y + ∂w/∂z = 0
    动量方程: ρ(∂u/∂t + u∂u/∂x + v∂u/∂y + w∂u/∂z) = -∂p/∂x + μ∇²u
    """
    # 一阶导数
    u_x = compute_gradients(u, x)
    u_y = compute_gradients(u, y)
    u_z = compute_gradients(u, z)
    u_t = compute_gradients(u, t)
    
    v_x = compute_gradients(v, x)
    v_y = compute_gradients(v, y)
    v_z = compute_gradients(v, z)
    v_t = compute_gradients(v, t)
    
    w_x = compute_gradients(w, x)
    w_y = compute_gradients(w, y)
    w_z = compute_gradients(w, z)
    w_t = compute_gradients(w, t)
    
    p_x = compute_gradients(p, x)
    p_y = compute_gradients(p, y)
    p_z = compute_gradients(p, z)
    
    # 二阶导数
    u_xx = compute_gradients(u_x, x)
    u_yy = compute_gradients(u_y, y)
    u_zz = compute_gradients(u_z, z)
    
    v_xx = compute_gradients(v_x, x)
    v_yy = compute_gradients(v_y, y)
    v_zz = compute_gradients(v_z, z)
    
    w_xx = compute_gradients(w_x, x)
    w_yy = compute_gradients(w_y, y)
    w_zz = compute_gradients(w_z, z)
    
    # 连续性方程残差
    continuity = u_x + v_y + w_z
    
    # 动量方程残差
    momentum_x = (density * (u_t + u * u_x + v * u_y + w * u_z) + 
                 p_x - viscosity * (u_xx + u_yy + u_zz))
    
    momentum_y = (density * (v_t + u * v_x + v * v_y + w * v_z) + 
                 p_y - viscosity * (v_xx + v_yy + v_zz))
    
    momentum_z = (density * (w_t + u * w_x + v * w_y + w * w_z) + 
                 p_z - viscosity * (w_xx + w_yy + w_zz))
    
    # 总损失
    loss_continuity = torch.mean(continuity ** 2)
    loss_momentum_x = torch.mean(momentum_x ** 2)
    loss_momentum_y = torch.mean(momentum_y ** 2)
    loss_momentum_z = torch.mean(momentum_z ** 2)
    
    loss_physics = loss_continuity + loss_momentum_x + loss_momentum_y + loss_momentum_z
    
    return loss_physics, {
        'continuity': loss_continuity.item(),
        'momentum_x': loss_momentum_x.item(),
        'momentum_y': loss_momentum_y.item(),
        'momentum_z': loss_momentum_z.item()
    }


if __name__ == "__main__":
    print("测试非自回归PINN模型...")
    
    # 创建模型
    model = NonAutoregressivePINN(
        layers_list=[128, 256, 256, 256, 256, 256, 256, 128],
        activation_name='Tanh',
        time_encoding_dim=64
    )
    
    # 测试前向传播
    batch_size = 100
    x = torch.randn(batch_size, 1)
    y = torch.randn(batch_size, 1)
    z = torch.randn(batch_size, 1)
    t_init = torch.randn(batch_size, 1)
    u_init = torch.randn(batch_size, 1)
    v_init = torch.randn(batch_size, 1)
    w_init = torch.randn(batch_size, 1)
    p_init = torch.randn(batch_size, 1)
    viscosity = torch.randn(batch_size, 1)
    inlet_init = torch.randn(batch_size, 1)
    t_target = torch.randn(batch_size, 1)
    inlet_target = torch.randn(batch_size, 1)
    
    u, v, w, p = model(x, y, z, t_init, u_init, v_init, w_init, p_init,
                       viscosity, inlet_init, t_target, inlet_target)
    
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: u={u.shape}, v={v.shape}, w={w.shape}, p={p.shape}")
    print("\n✅ 模型测试成功！")


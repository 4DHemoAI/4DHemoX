#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
非自回归多步预测PINN模型（4D Flow版本 - 无压力p）
输入: 9维初始状态 + 1维目标时间 + 64维时间编码 = 74维
输出: 3维 [u, v, w]
"""

import torch
import torch.nn as nn
import numpy as np
import math


def get_timestep_embedding(timesteps, embedding_dim):
    """
    时间位置编码（正弦/余弦编码）
    
    Args:
        timesteps: [N] 时间步索引（整数）
        embedding_dim: 编码维度
    
    Returns:
        embedding: [N, embedding_dim]
    """
    assert len(timesteps.shape) == 1, "timesteps must be 1D"
    
    half_dim = embedding_dim // 2
    emb = math.log(10000.0) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    
    if embedding_dim % 2 == 1:  # 如果维度是奇数，需要填充
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    
    return emb


class NonAutoregressivePINN(nn.Module):
    """非自回归PINN模型（4D Flow版本 - 无压力p）"""
    
    def __init__(self, layers_list, activation_name='Tanh', init_method='xavier_normal', 
                 last_act='Idn', use_norm=None, time_encoding_dim=64, time_encoding_max_steps=20):
        super().__init__()
        
        self.layers_list = layers_list
        self.activation_name = activation_name
        self.init_method = init_method
        self.last_act = last_act
        self.use_norm = use_norm
        self.time_encoding_dim = time_encoding_dim
        self.time_encoding_max_steps = time_encoding_max_steps
        
        # 激活函数
        if activation_name == 'Tanh':
            self.activation = nn.Tanh()
        elif activation_name == 'ReLU':
            self.activation = nn.ReLU()
        elif activation_name == 'Swish':
            self.activation = nn.SiLU()
        else:
            self.activation = nn.Tanh()
        
        # 输出层激活函数
        if last_act == 'Idn':
            self.last_activation = nn.Identity()
        elif last_act == 'Tanh':
            self.last_activation = nn.Tanh()
        else:
            self.last_activation = nn.Identity()
        
        # 输入维度：9初始状态 + 1目标时间 + time_encoding_dim时间编码
        input_dim = 9 + 1 + time_encoding_dim
        output_dim = 3
        
        # 构建网络层
        self.layers = nn.ModuleList()
        # 第一层：输入维度 -> 第一个隐藏层
        self.layers.append(nn.Linear(input_dim, layers_list[0]))
        # 中间层
        for i in range(len(layers_list) - 1):
            self.layers.append(nn.Linear(layers_list[i], layers_list[i+1]))
        # 最后一层：最后一个隐藏层 -> 输出维度
        self.layers.append(nn.Linear(layers_list[-1], output_dim))
        
        # 残差连接
        self.use_residual = True
        
        # 初始化权重
        self._initialize_weights()
        
        print(f"输入维度: {input_dim} (9初始状态 + 1目标时间 + {time_encoding_dim}位置编码)")
        print(f"输出维度: {output_dim} (u, v, w)")
        print(f"网络结构: [{input_dim}] -> {layers_list} -> [{output_dim}]")
        print(f"激活函数: {activation_name}")
        print(f"输出层激活: {last_act}")
        print(f"时间编码维度: {time_encoding_dim}")
    
    def _initialize_weights(self):
        """初始化权重"""
        for layer in self.layers:
            if self.init_method == 'xavier_normal':
                nn.init.xavier_normal_(layer.weight)
            elif self.init_method == 'xavier_uniform':
                nn.init.xavier_uniform_(layer.weight)
            elif self.init_method == 'kaiming_normal':
                nn.init.kaiming_normal_(layer.weight)
            elif self.init_method == 'kaiming_uniform':
                nn.init.kaiming_uniform_(layer.weight)
            else:
                nn.init.xavier_normal_(layer.weight)
            
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    
    def forward(self, x, y, z, t_init, u_init, v_init, w_init, viscosity, inlet_init, t_target, inlet_target=None):
        """
        前向传播
        
        Args:
            x, y, z: [N, 1] 空间坐标
            t_init: [N, 1] 初始时间
            u_init, v_init, w_init: [N, 1] 初始速度
            viscosity: [N, 1] 粘度系数
            inlet_init: [N, 1] 初始入口速度
            t_target: [N, 1] 目标时间
            inlet_target: [N, 1] 目标入口速度（可选）
        
        Returns:
            u_pred, v_pred, w_pred: [N, 1] 预测的速度
        """
        # 计算时间步索引（用于时间编码）
        time_step = 0.05  # 时间步长
        step_indices = ((t_target - t_init) / time_step).long().flatten()  # 确保1D
        step_indices = torch.clamp(step_indices, 0, self.time_encoding_max_steps - 1)
        
        # 时间位置编码
        time_encoding = get_timestep_embedding(step_indices, self.time_encoding_dim)
        
        # 拼接输入：9初始状态 + 1目标时间 + time_encoding_dim时间编码
        X = torch.cat([
            x, y, z, t_init, u_init, v_init, w_init, viscosity, inlet_init,  # 9维初始状态
            t_target,  # 1维目标时间
            time_encoding  # time_encoding_dim维时间编码
        ], dim=1).requires_grad_(True)
        
        # 前向传播（带残差连接）
        out = X
        for i, layer in enumerate(self.layers[:-1]):
            # 线性变换
            out_new = layer(out)
            
            # 残差连接（除了第一层）
            if self.use_residual and i > 0 and out.shape[1] == out_new.shape[1]:
                out = self.activation(out_new + out)
            else:
                out = self.activation(out_new)
        
        # 最后一层（无激活，除非指定）
        out = self.layers[-1](out)
        out = self.last_activation(out)
        
        # 分离输出
        return torch.tensor_split(out, out.size(1), dim=1)

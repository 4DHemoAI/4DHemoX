#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单步预测 PINN 模型（4D Flow 版本 - 无压力 p）

⚠️ 说明（关键点）：
- 这里的 `ResNet_PINN_SingleStep` 完全对齐旧工程里的实现
  `/data1/GroupData/qiuweixiu/Pinn/ModelFile/Model.py` 中的
  `ResNet_PINN_SingleStep`（in_layer + res_blocks + out_layer 结构）。
- 这样可以 **一模一样地加载** 旧 checkpoint 里的权重
  （键名为 `in_layer.*`, `res_blocks.ResBlock X.block.Linear Y.*`, `out_layer.*`），
  不再做任何“映射”或近似替换，避免性能严重劣化。

输入: 9 维  [x, y, z, t, u(t), v(t), w(t), viscosity, inlet_velocity]
输出: 3 维  [u(t+1), v(t+1), w(t+1)]
"""

import torch
import torch.nn as nn


class Sine(nn.Module):
    """Sine 激活函数（与旧模型保持一致）"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.sin(x)


class ResidualBlock_PINN(nn.Module):
    """与旧工程完全一致的 ResNet 残差块（名字/子模块结构都要一致）"""

    def __init__(self, in_dim, hidden_dim, out_dim, activation_name="Tanh", use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}
        norm_dict = {
            "BN": nn.BatchNorm1d(in_dim),
            "LN": nn.LayerNorm(in_dim),
            "GN": nn.GroupNorm(2, in_dim),
        }

        self.act = activation_name
        self.block = nn.Sequential()

        if use_norm is not None:
            self.block.add_module("Norm 0", norm_dict[use_norm])
        self.block.add_module("Linear 0", nn.Linear(in_dim, hidden_dim))
        self.block.add_module("Act 0", activation_dict[self.act])
        self.block.add_module("Linear 1", nn.Linear(hidden_dim, out_dim))
        self.block.add_module("Act 1", activation_dict[self.act])

    def forward(self, x):
        identity = x
        out = self.block(x)
        return out + identity


class ResNet_PINN_SingleStep(nn.Module):
    """
    单步预测 PINN 网络 - 时序预测版本（4D Flow 版本，无压力 p）

    结构与旧版 `ResNet_PINN_SingleStep` 保持一致：
    - `in_layer` 线性层
    - 若干 `res_blocks.ResBlock i.block.*` 残差块
    - `out_layer` 线性层

    只是在 **输入/输出维度** 上适配为当前 4D Flow 单步任务：
    - 输入:  9 维 [x, y, z, t, u(t), v(t), w(t), viscosity, inlet_velocity]
    - 输出:  3 维 [u(t+1), v(t+1), w(t+1)]
    """

    def __init__(
        self,
        layers_list,
        activation_name="Tanh",
        init_method="xavier_normal",
        last_act="Idn",
        use_norm=None,
    ):
        super().__init__()

        activation_dict = {
            "Sine": Sine(),
            "Tanh": nn.Tanh(),
            "Swish": nn.SiLU(),
            "Sigmoid": nn.Sigmoid(),
            "ReLU": nn.ReLU(),
            "Idn": nn.Identity(),
        }

        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])

        for i in range(self.num_res_blocks):
            res_block = ResidualBlock_PINN(
                layers_list[1],
                layers_list[1],
                layers_list[1],
                activation_name=activation_name,
                use_norm=use_norm,
            )
            self.res_blocks.add_module(f"ResBlock {i + 1}", res_block)

        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1], bias=True)

        self._init_weights()

    def _init_weights(self):
        # 与旧实现保持一致：只初始化 res_blocks 里的 Linear
        for name, param in self.res_blocks.named_parameters():
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith("bias"):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith("bias"):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, x, y, z, t, u, v, w, viscosity, inlet_velocity_magnitude):
        """
        前向传播 - 时序单步预测

        Args:
            x, y, z: 空间坐标 [N, 1]
            t: 当前时刻 [N, 1]
            u, v, w: 时刻 t 的速度分量 [N, 1]
            viscosity: 黏度系数 [N, 1]
            inlet_velocity_magnitude: 入口速度大小 [N, 1]
        Returns:
            u(t+1), v(t+1), w(t+1): 预测的下一时刻速度分量，每个 [N, 1]
        """
        X = torch.cat(
            [x, y, z, t, u, v, w, viscosity, inlet_velocity_magnitude], dim=1
        ).requires_grad_(True)

        h = self.in_layer(X)
        h = self.res_blocks(h)
        h = self.out_act(h)
        out = self.out_layer(h)  # [N, 3]

        return torch.tensor_split(out, out.size(1), dim=1)


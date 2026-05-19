import numpy as np
import torch
import torch.nn as nn

class Sine(nn.Module):
    """Sine activation function"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.sin(x)

def nonlinearity(x):
    # swish
    return x*torch.sigmoid(x)

##########################          MLP          ##########################
class Neural_Net(nn.Module):
    """A simple multilayer perceptron (MLP) neural network

    Paramters:
        layers_list (List): Number of input, hidden and output neurons.
        act_name (str): Type of activation function. Default is 'Tanh'.
        init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal'):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}
        self.act = activation_name
        self.init_method = init_method
        self.num_layers = len(layers_list) - 1

        self.base = nn.Sequential()
        for i in range(0, self.num_layers - 1):
            self.base.add_module(f"Linear {i}", nn.Linear(layers_list[i], layers_list[i + 1]))
            self.base.add_module(f"Act_fn {i}", activation_dict[self.act])
        self.base.add_module(f"Linear {self.num_layers - 1}",
                             nn.Linear(layers_list[self.num_layers - 1], layers_list[self.num_layers]))

        self.init_weights()

    def init_weights(self):
        for name, param in self.base.named_parameters():
            if self.init_method == "xavier_normal":
                if name.endswith("weight"):
                    nn.init.xavier_normal_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            elif self.init_method == "xavier_uniform":
                if name.endswith("weight"):
                    nn.init.xavier_uniform_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            else:
                raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, x, y, t):
        X = torch.cat([x, y, t], dim=1).requires_grad_(True)
        # X = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        out = self.base(X)
        # return out # 测试流函数假设
        return torch.tensor_split(out, out.size(1), dim=1)

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return

### ResNet网络为了解决深度网络中的退化问题，即网络层数越深，在数据集上表现的性能越差
##########################          FC with ResBlock          ##########################
class ResidualBlock(nn.Module):
    """Residual block class for the Residual Network"""

    def __init__(self, in_dim, hidden_dim, out_dim, activation_name="Tanh", use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}

        norm_dict = {"BN": nn.BatchNorm1d(), "LN": nn.LayerNorm(), "GN": nn.GroupNorm()}

        self.act = activation_name
        self.block = nn.Sequential()

        self.block.add_module("Act 0", activation_dict[self.act])
        self.block.add_module("Linear 0", nn.Linear(in_dim, hidden_dim))
        self.block.add_module("Act 1", activation_dict[self.act])
        self.block.add_module("Linear 1", nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        identity = x
        out = self.block(x)
        return out + identity


class ResidualBlock_PINN(nn.Module):
    """Residual block class for the Residual Network"""

    def __init__(self, in_dim, hidden_dim, out_dim, activation_name="Tanh", use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}

        norm_dict = {"BN": nn.BatchNorm1d(in_dim), "LN": nn.LayerNorm(in_dim), "GN": nn.GroupNorm(2,in_dim)}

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

class ResNet(nn.Module):
    """MLP with residual connections

    Paramters:
    layers_list (List): Number of input, hidden and output neurons.
    act_name (str): Type of activation function. Default is 'Tanh'.
    init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal'):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.blocks = nn.Sequential()
        self.blocks.add_module(f"Linear 0", nn.Linear(layers_list[0], layers_list[1]))

        for i in range(self.num_res_blocks):
            res_block = ResidualBlock(layers_list[1], layers_list[1], layers_list[1], activation_name=activation_name)
            self.blocks.add_module(f"ResBlock {i + 1}", res_block)
        self.blocks.add_module(f"Final_fn", activation_dict[activation_name])
        self.blocks.add_module(f"Linear_last", nn.Linear(layers_list[-2], layers_list[-1]))

        self.init_weights()

        self.T = torch.nn.Parameter(torch.tensor(1.0),requires_grad=True)

    def disable_batchnorm_tracking(self):
        """
        disable Batchnorm tracking stats to reduce dependency on dataset (this acts as InstanceNorm with affine when batch size is 1)
        """
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                # m.track_running_stats = False
                m.eval()
                # fix the bug mentioned in https://github.com/mli0603/stereo-transformer/issues/8
                # m.running_mean = None
                # m.running_var = None

    def init_weights(self):
        for name, param in self.blocks.named_parameters():
            if self.init_method == "xavier_normal":
                if name.endswith("weight"):
                    nn.init.xavier_normal_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            elif self.init_method == "xavier_uniform":
                if name.endswith("weight"):
                    nn.init.xavier_uniform_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            else:
                raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, x, y, z, t):
        X = torch.cat([x, y, z, t], dim=1).requires_grad_(True)
        out = self.blocks(X)
        return torch.tensor_split(out, out.size(1), dim=1)

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return

import math
def get_timestep_embedding(timesteps, embedding_dim):
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb

class ResNet_DDIM(nn.Module):
    """MLP with residual connections

    Paramters:
    layers_list (List): Number of input, hidden and output neurons.
    act_name (str): Type of activation function. Default is 'Tanh'.
    init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal',last_act='Idn',use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU(), "Sigmoid": nn.Sigmoid(), "ReLU": nn.ReLU(),"Idn": nn.Identity()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks_enc = nn.Sequential()
        self.res_blocks_dec = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])

        for i in range(self.num_res_blocks//2):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1], activation_name=activation_name,use_norm=use_norm)
            self.res_blocks_enc.add_module(f"ResBlock {i + 1}", res_block)

        for i in range(self.num_res_blocks//2):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1], activation_name=activation_name,use_norm=use_norm)
            self.res_blocks_dec.add_module(f"ResBlock {i + 1}", res_block)

        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1],bias=True)

        self.init_weights()

        self.T = torch.nn.Parameter(torch.tensor(1.0),requires_grad=True)

        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(layers_list[1],
                            layers_list[1]),
            torch.nn.Linear(layers_list[1],
                            layers_list[1]),
        ])
        self.temb_proj = torch.nn.Linear(layers_list[1],layers_list[1])
        self.ndf = layers_list[1]

    def disable_batchnorm_tracking(self):
        """
        disable Batchnorm tracking stats to reduce dependency on dataset (this acts as InstanceNorm with affine when batch size is 1)
        """
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                # m.track_running_stats = False
                m.eval()
                # fix the bug mentioned in https://github.com/mli0603/stereo-transformer/issues/8
                # m.running_mean = None
                # m.running_var = None

    def init_weights(self):
        for name, param in self.res_blocks_enc.named_parameters():
            print(name)
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")
        for name, param in self.res_blocks_dec.named_parameters():
            print(name)
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, X, s):

        temb = get_timestep_embedding(s, self.ndf)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)
        h = self.in_layer(X)
        h = h + temb
        h = self.res_blocks_enc(h)
        temb = self.temb_proj(temb)
        h = h + temb
        h = self.res_blocks_dec(h)
        h = self.out_act(h)
        out = self.out_layer(h)
        return out

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return

class ResNet_DDIM_Fast(nn.Module):
    """MLP with residual connections

    Paramters:
    layers_list (List): Number of input, hidden and output neurons.
    act_name (str): Type of activation function. Default is 'Tanh'.
    init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal',last_act='Idn',use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU(), "Sigmoid": nn.Sigmoid(), "ReLU": nn.ReLU(),"Idn": nn.Identity()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])

        for i in range(self.num_res_blocks):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1], activation_name=activation_name,use_norm=use_norm)
            self.res_blocks.add_module(f"ResBlock {i + 1}", res_block)

        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1],bias=True)

        self.init_weights()

        self.T = torch.nn.Parameter(torch.tensor(1.0),requires_grad=True)

        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(layers_list[1],
                            layers_list[1]),
            torch.nn.Linear(layers_list[1],
                            layers_list[1]),
        ])
        self.xt_proj = torch.nn.Linear(layers_list[1],layers_list[1])
        self.ndf = layers_list[1]
        self.xt_in_layer = nn.Linear(layers_list[0], layers_list[1])
        self.phi = torch.nn.Parameter(torch.zeros((self.ndf)),requires_grad=True)

    def disable_batchnorm_tracking(self):
        """
        disable Batchnorm tracking stats to reduce dependency on dataset (this acts as InstanceNorm with affine when batch size is 1)
        """
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                # m.track_running_stats = False
                m.eval()
                # fix the bug mentioned in https://github.com/mli0603/stereo-transformer/issues/8
                # m.running_mean = None
                # m.running_var = None

    def init_weights(self):
        for name, param in self.res_blocks.named_parameters():
            print(name)
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, X, s):

        # temb = get_timestep_embedding(s, self.ndf)
        # temb = self.temb.dense[0](temb)
        # temb = nonlinearity(temb)
        # temb = self.temb.dense[1](temb)
        # ht = self.xt_in_layer(X[:,3:])
        # ht = ht + temb
        h = self.in_layer(X[:,:3])
        #h = self.xt_proj(ht)*self.phi + h
        h = self.res_blocks(h)
        h = self.out_act(h)
        out = self.out_layer(h)
        # out_eqn = self.eqn_head(h)
        # out = torch.cat([out[:,:3],out_eqn],dim=1)
        return out

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return

class ResNet_PINN(nn.Module):
    """MLP with residual connections

    Paramters:
    layers_list (List): Number of input, hidden and output neurons.
    act_name (str): Type of activation function. Default is 'Tanh'.
    init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal',last_act='Idn',use_norm=None):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU(), "Sigmoid": nn.Sigmoid(), "ReLU": nn.ReLU(),"Idn": nn.Identity()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])

        for i in range(self.num_res_blocks):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1], activation_name=activation_name,use_norm=use_norm)
            self.res_blocks.add_module(f"ResBlock {i + 1}", res_block)

        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1],bias=True)

        self.init_weights()

        self.T = torch.nn.Parameter(torch.tensor(1.0),requires_grad=True)

        self.eqn_head = nn.Sequential(nn.Linear(layers_list[-2], 128, bias=True),
                                      activation_dict[last_act],
                                      nn.Linear(128, 7, bias=True))


    def disable_batchnorm_tracking(self):
        """
        disable Batchnorm tracking stats to reduce dependency on dataset (this acts as InstanceNorm with affine when batch size is 1)
        """
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                # m.track_running_stats = False
                m.eval()
                # fix the bug mentioned in https://github.com/mli0603/stereo-transformer/issues/8
                # m.running_mean = None
                # m.running_var = None

    def init_weights(self):
        for name, param in self.res_blocks.named_parameters():
            print(name)
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, x, y, z, t):
        # print(type(x), type(y), type(z), type(t))
        X = torch.cat([x, y, z, t], dim=1).requires_grad_(True)
        h = self.in_layer(X)
        h = self.res_blocks(h)
        h = self.out_act(h)
        out = self.out_layer(h)[:,:4]
        #out_eqn = self.eqn_head(h)
        #out = torch.cat([out[:,:3],out_eqn],dim=1)
        return torch.tensor_split(out, out.size(1), dim=1)

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return

##########################     Single-Step PINN     ##########################
class ResNet_PINN_SingleStep(nn.Module):
    """单步预测PINN网络 - 时序预测版本
    
    ⚠️ 时序预测逻辑：
    输入: [x, y, z, t, u(t), v(t), w(t), p(t), viscosity, inlet_velocity_magnitude] (10维)
    - x, y, z: 空间坐标
    - t: 当前时刻
    - u(t), v(t), w(t): 时刻t的速度分量
    - p(t): 时刻t的压力
    - viscosity: 黏度系数
    - inlet_velocity_magnitude: t时刻输入边界入流速度（inlet中velocity-magnitude的最大值）
    
    输出: [u(t+1), v(t+1), w(t+1), p(t+1)] (4维) - 预测的下一时刻流场变量
    """
    
    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal',
                 last_act='Idn',
                 use_norm=None):
        super().__init__()
        
        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU(), 
                          "Sigmoid": nn.Sigmoid(), "ReLU": nn.ReLU(), "Idn": nn.Identity()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])
        
        for i in range(self.num_res_blocks):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1], 
                                          activation_name=activation_name, use_norm=use_norm)
            self.res_blocks.add_module(f"ResBlock {i + 1}", res_block)
        
        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1], bias=True)
        
        self.init_weights()
        
        self.T = torch.nn.Parameter(torch.tensor(1.0), requires_grad=True)
    
    def disable_batchnorm_tracking(self):
        """Disable Batchnorm tracking stats"""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
    
    def init_weights(self):
        for name, param in self.res_blocks.named_parameters():
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")
    
    def forward(self, x, y, z, t, u, v, w, p, viscosity, inlet_velocity_magnitude):
        """
        前向传播 - 时序预测
        
        Args:
            x, y, z: 空间坐标 [N, 1]
            t: 当前时刻 [N, 1]
            u, v, w: 时刻t的速度分量 [N, 1]
            p: 时刻t的压力 [N, 1]
            viscosity: 黏度系数 [N, 1]
            inlet_velocity_magnitude: t时刻输入边界入流速度（inlet中velocity-magnitude的最大值）[N, 1]
        
        Returns:
            u(t+1), v(t+1), w(t+1), p(t+1): 预测的下一时刻流场变量，每个 [N, 1]
        """
        X = torch.cat([x, y, z, t, u, v, w, p, viscosity, inlet_velocity_magnitude], dim=1).requires_grad_(True)

        
        h = self.in_layer(X)
        h = self.res_blocks(h)
        h = self.out_act(h)
        out = self.out_layer(h)  # [N, 4]
        
        return torch.tensor_split(out, out.size(1), dim=1)
    
    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return


class ResNet_PINN_MultiStep(nn.Module):
    """多步预测PINN网络
    
    输入: [x, y, z, t, viscosity, inlet_velocity_magnitude] (6维)
    - x, y, z: 空间坐标
    - t: 时间
    - viscosity: 黏度系数
    - inlet_velocity_magnitude: t时刻输入边界入流速度（inlet中velocity-magnitude的最大值）
    
    输出: [u, v, w, p] (4维) - 预测的流场变量
    """
    
    def __init__(self, layers_list,
                 activation_name='Tanh',
                 init_method='xavier_normal',
                 last_act='Idn',
                 use_norm=None):
        super().__init__()
        
        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU(),
                          "Sigmoid": nn.Sigmoid(), "ReLU": nn.ReLU(), "Idn": nn.Identity()}
        self.init_method = init_method
        self.num_res_blocks = len(layers_list) - 2
        self.res_blocks = nn.Sequential()
        self.in_layer = nn.Linear(layers_list[0], layers_list[1])
        
        for i in range(self.num_res_blocks):
            res_block = ResidualBlock_PINN(layers_list[1], layers_list[1], layers_list[1],
                                          activation_name=activation_name, use_norm=use_norm)
            self.res_blocks.add_module(f"ResBlock {i + 1}", res_block)
        
        self.out_act = activation_dict[last_act]
        self.out_layer = nn.Linear(layers_list[-2], layers_list[-1], bias=True)
        
        self.init_weights()
        
        self.T = torch.nn.Parameter(torch.tensor(1.0), requires_grad=True)
    
    def disable_batchnorm_tracking(self):
        """Disable Batchnorm tracking stats"""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
    
    def init_weights(self):
        for name, param in self.res_blocks.named_parameters():
            if "Linear" in name:
                if self.init_method == "xavier_normal":
                    if name.endswith("weight"):
                        nn.init.xavier_normal_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                elif self.init_method == "xavier_uniform":
                    if name.endswith("weight"):
                        nn.init.xavier_uniform_(param)
                    elif name.endswith('bias'):
                        nn.init.zeros_(param)
                else:
                    raise ValueError(f"{self.init_method} Not implemented yet!")
    
    def forward(self, x, y, z, t, viscosity, inlet_velocity_magnitude):
        """
        前向传播 (多步预测版本)
        
        Args:
            x, y, z: 空间坐标 [N, 1]
            t: 时间 [N, 1]
            viscosity: 黏度系数 [N, 1]
            inlet_velocity_magnitude: t时刻输入边界入流速度（inlet中velocity-magnitude的最大值）[N, 1]
        
        Returns:
            u, v, w, p: 预测的流场变量，每个 [N, 1]
        """
        X = torch.cat([x, y, z, t, viscosity, inlet_velocity_magnitude], dim=1).requires_grad_(True)
        
        h = self.in_layer(X)
        h = self.res_blocks(h)
        h = self.out_act(h)
        out = self.out_layer(h)  # [N, 4]
        
        return torch.tensor_split(out, out.size(1), dim=1)
    
    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return


### 通过简单的傅里叶特征映射传递输入点可以使多层感知器在低纬问题域中学习高频函数
### 1.MLP难以学习高频函数，这一现象被称为"频谱偏差"，傅里叶特征映射可以用于克服基于坐标的MLP的频谱偏差现象，使其能够学习更高的频率
### 2.使用核回归和神经正切核（NTK）进行建模
class DenseNet(nn.Module):
    """Dense Residual Neural network class with Fourier features, to enable multilayer perceptron
    (MLP) to learn high-frequency functions in low-dimensional problem domains.

    Paramters:
    layers_list (List): Number of input, hidden and output neurons
    num_res_blocks (int): Number of residual network blocks. Default=5
    num_layers_per_block (int): Number of layers per block .Default=2
    fourier_features (bool): If to use fourier features. Default is True
    tune_beta (bool): Default=True
    m_freqs (int): fourier frequency. Default=100
    sigma (int): std value for tuning fourier features. Default=10
    act_name (str): Type of activation function. Default is 'Tanh'.
    init_method (str)：Weight initialization method. Default is 'xavier_normal'.
    """

    def __init__(self, layers_list, num_res_blocks=5, num_layers_per_block=2,
                 act_name='Tanh', init_method="xavier_normal",
                 fourier_features=True, tune_beta=True, m_freqs=100, sigma=10):
        super().__init__()

        activation_dict = {"Sine": Sine(), "Tanh": nn.Tanh(), "Swish": nn.SiLU()}
        self.layers_list = layers_list
        self.num_res_blocks = num_res_blocks
        self.num_layers_per_block = num_layers_per_block
        self.activation = activation_dict[act_name]
        self.init_method = init_method
        self.tune_beta = tune_beta

        if tune_beta:
            self.beta0 = nn.Parameter(torch.ones(1, 1))
            self.brta = nn.Parameter(torch.ones(self.num_res_block, self.num_layers_per_block))

        self.first = nn.Linear(layers_list[0], layers_list[1])
        self.resblocks = nn.ModuleList([
            nn.ModuleList([nn.Linear(layers_list[1], layers_list[1])
                           for _ in range(num_layers_per_block)])
            for _ in range(num_res_blocks)])
        self.last = nn.Linear(layers_list[1], layers_list[-1])

        if fourier_features:
            self.first = nn.Linear(2 * m_freqs, layers_list[1])
            self.B = nn.Parameter(sigma * torch.randn(layers_list[0], m_freqs))
        self.init_weights()

    def init_weights(self):
        for name, param in self.base.named_parameters():
            if self.init_method == "xavier_normal":
                if name.endswith("weight"):
                    nn.init.xavier_normal_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            elif self.init_method == "xavier_uniform":
                if name.endswith("weight"):
                    nn.init.xavier_uniform_(param)
                elif name.endswith('bias'):
                    nn.init.zeros_(param)
            else:
                raise ValueError(f"{self.init_method} Not implemented yet!")

    def forward(self, x, y, t):
        X = torch.cat([x, y, t], dim=1).requires_grad_(True)

        if self.fourier_features:
            cosx = torch.cos(torch.matmul(X, self.B))
            sinx = torch.sin(torch.matmul(X, self.B))
            X = torch.cat((cosx, sinx), dim=1)
            X = self.activation(self.beta0 * self.first(X))
        else:
            X = self.activation(self.beta0 * self.first(X))

        for i in range(self.num_res_blocks):
            z = self.activation(self.beta[i][0] * self.resblocks[i][0](X))
            for j in range(1, self.num_layers_per_block):
                z = self.activation(self.beta[i][j] * self.resblocks[i][j][z])
                X = z + X
        out = self.last(X)
        return torch.tensor_split(out, out.size(1), dim=1)

    @property
    def model_capacity(self):
        num_learnable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_layers = len(list(self.parameters()))
        print(f"\nNumber of layers: {num_layers}\n"
              f"Number of trainable parameters: {num_learnable_params}")
        return
from typing import List, Dict, Optional

import torch
import numpy as np
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .Adam import Adam
from .utilities3 import MatReader, count_params
from ..base_model import AutoCfdModel

torch.manual_seed(0)
np.random.seed(0)


class SpectralConv3d_fast(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d_fast, self).__init__()

        """
        3D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        # Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(  # type: ignore
            self.scale
            * torch.rand(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                dtype=torch.cfloat,
            )
        )
        self.weights2 = nn.Parameter(  # type: ignore
            self.scale
            * torch.rand(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                dtype=torch.cfloat,
            )
        )
        self.weights3 = nn.Parameter(  # type: ignore
            self.scale
            * torch.rand(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                dtype=torch.cfloat,
            )
        )
        self.weights4 = nn.Parameter(  # type: ignore
            self.scale
            * torch.rand(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                self.modes3,
                dtype=torch.cfloat,
            )
        )

    # Complex multiplication
    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x, y, z), (in_channel, out_channel, x, y, z)
        # -> (batch, out_channel, x, y, z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coeffcients up to factor of e^(- something constant)
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x.size(-3),
            x.size(-2),
            x.size(-1) // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        
        # Corner 1: modes1 x modes2 x modes3
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1
        )
        # Corner 2: modes1 x modes2 x modes3 (negative in z)
        out_ft[:, :, :self.modes1, :self.modes2, -self.modes3:] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, :self.modes2, -self.modes3:], self.weights2
        )
        # Corner 3: modes1 x modes2 x modes3 (negative in y)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3
        )
        # Corner 4: modes1 x modes2 x modes3 (negative in y and z)
        out_ft[:, :, :self.modes1, -self.modes2:, -self.modes3:] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, -self.modes2:, -self.modes3:], self.weights4
        )

        # Return to physical space
        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x


class FnoBlock3d(nn.Module):
    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        modes1: int,
        modes2: int,
        modes3: int,
        act_fn: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.act_fn = act_fn

        self.conv0 = SpectralConv3d_fast(
            self.in_chan, self.out_chan, self.modes1, self.modes2, self.modes3
        )
        self.w0 = nn.Conv3d(self.in_chan, self.out_chan, 1)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        if self.act_fn is not None:
            x = self.act_fn(x)
        return x


class Fno3d(AutoCfdModel):
    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        n_case_params: int,
        loss_fn: nn.Module,
        num_layers: int,
        modes1: int = 8,
        modes2: int = 8,
        modes3: int = 8,
        hidden_dim: int = 20,
        padding: Optional[int] = None,
    ):
        super().__init__(loss_fn)

        """
        The overall 3D network. It contains multiple layers of the 3D Fourier layer.
        1. Lift the input to the desire channel dimension by self.fc0 .
        2. Multiple layers of the integral operators u' = (W + K)(u).
            W defined by self.w; K defined by self.conv .
        3. Project from the channel space to the output space by self.fc1
            and self.fc2 .
        """
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.n_case_params = n_case_params
        self.num_layers = num_layers
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.hidden_dim = hidden_dim
        self.padding = padding  # pad the domain if input is non-periodic

        self.act_fn = nn.GELU()
        # Channel projection into `hidden_dim` channels
        # +1 for mask, +3 for coordinates
        self.fc0 = nn.Conv3d(
            in_chan + 3 + 1 + n_case_params,
            self.hidden_dim,
            1,
            1,
            0,
        )

        # FNO blocks
        blocks = []
        for _ in range(self.num_layers):
            blocks.append(
                FnoBlock3d(
                    self.hidden_dim,
                    self.hidden_dim,
                    self.modes1,
                    self.modes2,
                    self.modes3,
                    self.act_fn,
                )
            )
        self.blocks = nn.Sequential(*blocks)

        self.fc1 = nn.Conv3d(self.hidden_dim, 128, 1, 1, 0)
        self.fc2 = nn.Conv3d(128, self.out_chan, 1, 1, 0)

    def forward(
        self,
        inputs: Tensor,
        case_params: Tensor,
        mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> Dict:
        """
        Args:
        - input: (b, c, d, h, w)
        - labels: (b, c, d, h, w)
        - mask: (b, d, h, w), a binary mask for indicating the geometry
                1 for interior, 0 for obstacles.

        Returns: a tensor of shape (b, c, d, h, w), the solution at
            the next timestep
        """
        batch_size, n_chan, depth, height, width = inputs.shape

        if mask is None:
            # When there is no mask, we assume that there is no obstacles.
            mask = torch.ones((batch_size, 1, depth, height, width)).to(inputs.device)
        else:
            if mask.dim() == 4:  # (B, d, h, w)
                mask = mask.unsqueeze(1)  # (B, 1, d, h, w)
        inputs = torch.cat([inputs, mask], dim=1)  # (B, c + 1, d, h, w)

        # Physical properties
        props = case_params  # (B, p)
        props = props.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, p, 1, 1, 1)
        props = props.repeat(1, 1, depth, height, width)  # (B, p, D, H, W)

        # Append (x, y, z) coordinates to every location
        grid = self.get_coords(inputs.shape, inputs.device)  # (b, 3, d, h, w)
        inputs = torch.cat(
            (inputs, grid, props), dim=1
        )  # (b, c + 1 + 3 + n_case_params, d, h, w)

        # Project channels
        inputs = self.fc0(inputs)  # (b, hidden_dim, d, h, w)
        
        if self.padding is not None:
            # pad the domain if input is non-periodic
            inputs = F.pad(inputs, [0, self.padding, 0, self.padding, 0, self.padding])

        inputs = self.blocks(inputs)  # (b, hidden_dim, d, h, w)
        
        if self.padding is not None:
            # unpad the domain if input was padded
            inputs = inputs[..., : -self.padding, : -self.padding, : -self.padding]

        inputs = self.fc1(inputs)  # (b, 128, d, h, w)
        inputs = self.act_fn(inputs)
        preds = self.fc2(inputs)  # (b, c_out, d, h, w)
        new_mask = torch.concatenate([mask for i in range(self.out_chan)], dim=1)
        # Masked locations are not prediction
        if labels is not None:
            labels = labels[:, :self.out_chan]
            loss = self.loss_fn(preds=preds[new_mask], labels=labels[new_mask])
            return dict(
                preds=preds,
                labels=labels,
                mask=new_mask,
                loss=loss,
            )
        return dict(preds=preds)

    def get_coords(self, shape, device):
        """
        Return a tensor of shape (b, 3, d, h, w) such that the element at
        [:, :, i, j, k] is the (x, y, z) coordinates at the grid location (i, j, k).
        """
        bsz, c, size_d, size_h, size_w = shape
        grid_d = torch.tensor(np.linspace(0, 1, size_d), dtype=torch.float)
        grid_d = grid_d.reshape(1, 1, size_d, 1, 1).repeat([bsz, 1, 1, size_h, size_w])
        grid_h = torch.tensor(np.linspace(0, 1, size_h), dtype=torch.float)
        grid_h = grid_h.reshape(1, 1, 1, size_h, 1).repeat([bsz, 1, size_d, 1, size_w])
        grid_w = torch.tensor(np.linspace(0, 1, size_w), dtype=torch.float)
        grid_w = grid_w.reshape(1, 1, 1, 1, size_w).repeat([bsz, 1, size_d, size_h, 1])
        coords = torch.cat([grid_d, grid_h, grid_w], dim=1).to(device)  # (b, 3, d, h, w)
        return coords

    def generate(
        self,
        inputs: Tensor,
        case_params: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        outputs = self.forward(
            inputs=inputs, case_params=case_params, mask=mask
        )  # (b, c, d, h, w)
        preds = outputs["preds"]
        return preds

    def generate_many(
        self, inputs: Tensor, case_params: Tensor, mask: Tensor, steps: int
    ) -> List[Tensor]:
        """
        Args:
            x (Tensor): (c, d, h, w)
            case_params (Tensor): (p)
            mask (Tensor): (d, h, w), 1 for interior, 0 for obstacles.
        Returns:
            output: (steps, c, d, h, w)
        """
        assert len(inputs.shape) == len(case_params.shape) + 3
        if inputs.dim() == 4:
            # Add a dimension for batch size of 1
            inputs = inputs.unsqueeze(0)
            case_params = case_params.unsqueeze(0)
            mask = mask.unsqueeze(0)
        assert inputs.shape[0] == case_params.shape[0] == mask.shape[0]

        cur_frame = inputs  # (b, c, d, h, w)
        preds = []
        for _ in range(steps):
            cur_frame = self.generate(
                inputs=cur_frame, case_params=case_params, mask=mask
            )
            preds.append(cur_frame)
        return preds


# 3D数据加载和训练示例
if __name__ == "__main__":
    # 示例参数 - 需要根据实际3D数据调整
    TRAIN_PATH = "data/ns_3d_data_V100_N1000_T50_1.mat"  # 假设的3D数据路径
    TEST_PATH = "data/ns_3d_data_V100_N1000_T50_2.mat"

    ntrain = 1000
    ntest = 200

    modes1 = 8  # 3D中通常使用较少的模式以减少计算复杂度
    modes2 = 8
    modes3 = 8
    width = 20

    batch_size = 10  # 3D中batch size通常较小
    batch_size2 = batch_size

    epochs = 500
    learning_rate = 0.001
    scheduler_step = 100
    scheduler_gamma = 0.5

    print(epochs, learning_rate, scheduler_step, scheduler_gamma)

    path = (
        "ns_fourier_3d_rnn_V10000_T20_N"
        + str(ntrain)
        + "_ep"
        + str(epochs)
        + "_m"
        + str(modes1)
        + "_w"
        + str(width)
    )
    path_model = "model/" + path
    path_train_err = "results/" + path + "train.txt"
    path_test_err = "results/" + path + "test.txt"
    path_image = "image/" + path

    sub = 1
    D = 32  # 3D数据的深度维度
    H = 64
    W = 64
    T_in = 5   # 3D中通常使用较少的时间步作为输入
    T = 5
    step = 1

    ################################################################
    # load 3D data (需要根据实际数据格式调整)
    ################################################################

    # 假设数据格式为 (样本数, 空间维度D, H, W, 时间步)
    reader = MatReader(TRAIN_PATH)
    # 假设数据字段名为 'u_3d'
    train_a = reader.read_field("u_3d")[:ntrain, ::sub, ::sub, ::sub, :T_in]  # type: ignore  # noqa
    train_u = reader.read_field("u_3d")[:ntrain, ::sub, ::sub, ::sub, T_in:T+T_in]  # type: ignore # noqa

    reader = MatReader(TEST_PATH)
    test_a = reader.read_field("u_3d")[-ntest:, ::sub, ::sub, ::sub, :T_in]  # type: ignore  # noqa
    test_u = reader.read_field("u_3d")[-ntest:, ::sub, ::sub, ::sub, T_in:T+T_in]  # type: ignore  # noqa

    print(train_u.shape)  # type: ignore
    print(test_u.shape)  # type: ignore
    assert D == train_u.shape[-3]  # type: ignore
    assert H == train_u.shape[-2]  # type: ignore  
    assert W == train_u.shape[-1]  # type: ignore
    assert T == train_u.shape[-1]  # type: ignore

    # 重塑数据格式为 (样本数, 通道数, D, H, W)
    train_a = train_a.reshape(ntrain, T_in, D, H, W).permute(0, 1, 2, 3, 4)  # type: ignore
    test_a = test_a.reshape(ntest, T_in, D, H, W).permute(0, 1, 2, 3, 4)  # type: ignore
    train_u = train_u.reshape(ntrain, T, D, H, W).permute(0, 1, 2, 3, 4)  # type: ignore
    test_u = test_u.reshape(ntest, T, D, H, W).permute(0, 1, 2, 3, 4)  # type: ignore

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_a, train_u),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(test_a, test_u),
        batch_size=batch_size,
        shuffle=False,
    )

    ################################################################
    # training and evaluation
    ################################################################

    # 创建损失函数
    loss_fn = nn.MSELoss()

    model = Fno3d(
        in_chan=T_in, 
        out_chan=1,  # 假设输出单个物理量
        n_case_params=0,  # 根据实际情况调整
        loss_fn=loss_fn,
        num_layers=4,
        modes1=modes1,
        modes2=modes2,
        modes3=modes3,
        hidden_dim=width
    ).cuda()

    print(f"Number of parameters: {count_params(model)}")
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)  # type: ignore  # noqa
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=scheduler_step, gamma=scheduler_gamma  # type: ignore  # noqa
    )
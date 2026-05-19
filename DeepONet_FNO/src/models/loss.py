from typing import List

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .auto_deeponet_3d_physics import CustomNSLoss


class MseLoss(nn.Module):
    def __init__(self, normalize: bool, is_masked: bool = False):
        super().__init__()
        self.normalize = normalize
        self.is_masked = is_masked

    def get_score_names(self) -> List[str]:
        names = [
            'mse', 'mae', 'me', 'rmse', 'nrmse', 'vrmse', 'cc'
        ]
        if self.normalize:
            names += ['nmse']
        return names

    def forward(self, preds: Tensor, labels: Tensor) -> dict[str, Tensor]:
        '''
        Args:
        - mask: 1 for valid pixels, 0 for invalid pixels.
        '''
        mse = F.mse_loss(input=preds, target=labels)
        mae = F.l1_loss(input=preds, target=labels)

        preds_flat = preds.flatten()
        labels_flat = labels.flatten()

        # ME (Maximum Error) - 最大误差
        me = torch.max(torch.abs(preds_flat - labels_flat))

        rmse = torch.sqrt(mse)

        # nRMSE (Normalized RMSE) - 归一化均方根误差
        data_range = torch.max(labels_flat) - torch.min(labels_flat)
        # data_range = torch.mean(labels_flat)
        # 避免除零错误
        if data_range > 0:
            nrmse = rmse / data_range
        else:
            nrmse = float('inf')  # 如果数据范围为零，返回无穷大

        # VRMSE (Variability RMSE) - 变异性归一化RMSE
        labels_mean = torch.mean(labels_flat)
        variability = torch.sqrt(torch.mean((labels_flat - labels_mean) ** 2))
        # 避免除零错误
        if variability > 0:
            vrmse = rmse / variability
        else:
            vrmse = float('inf')  # 如果变异性为零，返回无穷大

        # CC (Correlation Coefficient) - 相关系数（皮尔逊）
        # 使用PyTorch内置的相关系数计算
        if len(preds_flat) > 1:  # 需要至少2个点计算相关系数
            cc = torch.corrcoef(torch.stack([preds_flat, labels_flat]))[0, 1]
        else:
            cc = float('nan')  # 数据点不足，返回NaN

        result = dict(
            mse=mse,
            mae=mae,
            me=me,
            rmse=rmse,
            nrmse=nrmse,
            vrmse=vrmse,
            cc=cc,
        )
        if self.normalize:
            result['nmse'] = mse / torch.square(labels).mean()
            # result['mre'] = mae / torch.abs(labels).mean()
        return result


def loss_name_to_fn(name: str, masked: bool = False) -> MseLoss:
    name = name.lower()
    if masked:
        raise NotImplementedError
    else:
        if name == 'mse':
            return MseLoss(normalize=False)
        elif name == 'nmse':
            return MseLoss(normalize=True)
        elif name == 'physics':
            return CustomNSLoss()
        else:
            raise NotImplementedError

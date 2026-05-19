from torch import Tensor
import torch.nn as nn

from .fno3d_multi import Fno3dMulti


class Fno3dMultiCrossReality(Fno3dMulti):
    target_channel_indices = (1, 2, 3)

    def __init__(
        self,
        in_chan: int,
        n_case_params: int,
        loss_fn: nn.Module,
        num_layers: int,
        out_steps: int = 20,
        modes1: int = 8,
        modes2: int = 8,
        modes3: int = 8,
        hidden_dim: int = 20,
        padding=None,
    ):
        super().__init__(
            in_chan=in_chan,
            out_chan=len(self.target_channel_indices),
            n_case_params=n_case_params,
            loss_fn=loss_fn,
            num_layers=num_layers,
            out_steps=out_steps,
            modes1=modes1,
            modes2=modes2,
            modes3=modes3,
            hidden_dim=hidden_dim,
            padding=padding,
        )

    def _prepare_labels(self, labels: Tensor) -> Tensor:
        if labels.dim() == 6:
            if labels.shape[1] != self.out_steps:
                raise ValueError(
                    "Fno3dMultiCrossReality expects labels shaped as "
                    "(B, out_steps, C, D, H, W) or (B, out_steps, D, H, W)."
                )
            if labels.shape[2] == self.out_chan:
                selected = labels
            elif labels.shape[2] > self.target_channel_indices[-1]:
                selected = labels[:, :, self.target_channel_indices]
            else:
                raise ValueError(
                    "Fno3dMultiCrossReality expects labels with channels [p, u, v, w]."
                )
            batch_size, _, _, depth, height, width = selected.shape
            return selected.reshape(
                batch_size,
                self.out_steps * self.out_chan,
                depth,
                height,
                width,
            )

        if labels.dim() == 5 and labels.shape[1] == self.out_steps * self.out_chan:
            return labels

        raise ValueError(
            "Fno3dMultiCrossReality expects labels shaped as "
            "(B, out_steps, C, D, H, W) or flattened as "
            "(B, out_steps * 3, D, H, W)."
        )
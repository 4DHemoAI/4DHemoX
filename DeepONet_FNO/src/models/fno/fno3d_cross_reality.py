from typing import Dict, List, Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .fno3d import Fno3d


class Fno3dCrossReality(Fno3d):
    target_channel_indices = (1, 2, 3)

    def __init__(
        self,
        in_chan: int,
        n_case_params: int,
        loss_fn: nn.Module,
        num_layers: int,
        modes1: int = 8,
        modes2: int = 8,
        modes3: int = 8,
        hidden_dim: int = 20,
        padding: Optional[int] = None,
    ):
        super().__init__(
            in_chan=in_chan,
            out_chan=len(self.target_channel_indices),
            n_case_params=n_case_params,
            loss_fn=loss_fn,
            num_layers=num_layers,
            modes1=modes1,
            modes2=modes2,
            modes3=modes3,
            hidden_dim=hidden_dim,
            padding=padding,
        )

    def _prepare_labels(self, labels: Tensor) -> Tensor:
        if labels.shape[1] <= self.target_channel_indices[-1]:
            raise ValueError(
                "Fno3dCrossReality expects labels with channels [p, u, v, w]."
            )
        return labels[:, self.target_channel_indices]

    def forward(
        self,
        inputs: Tensor,
        case_params: Tensor,
        mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> Dict:
        batch_size, _, depth, height, width = inputs.shape

        if mask is None:
            mask = torch.ones(
                (batch_size, 1, depth, height, width),
                dtype=torch.bool,
                device=inputs.device,
            )
        else:
            if mask.dim() == 4:
                mask = mask.unsqueeze(1)
            mask = mask.to(device=inputs.device, dtype=torch.bool)
        inputs = torch.cat([inputs, mask.to(dtype=inputs.dtype)], dim=1)

        props = case_params.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        props = props.repeat(1, 1, depth, height, width)

        grid = self.get_coords(inputs.shape, inputs.device)
        inputs = torch.cat((inputs, grid, props), dim=1)

        inputs = self.fc0(inputs)

        if self.padding is not None:
            inputs = F.pad(inputs, [0, self.padding, 0, self.padding, 0, self.padding])

        inputs = self.blocks(inputs)

        if self.padding is not None:
            inputs = inputs[..., : -self.padding, : -self.padding, : -self.padding]

        inputs = self.fc1(inputs)
        inputs = self.act_fn(inputs)
        preds = self.fc2(inputs)
        new_mask = mask.expand(-1, self.out_chan, -1, -1, -1)

        if labels is not None:
            labels = self._prepare_labels(labels)
            loss = self.loss_fn(preds=preds[new_mask], labels=labels[new_mask])
            return dict(
                preds=preds,
                labels=labels,
                mask=new_mask,
                loss=loss,
            )
        return dict(preds=preds)

    def generate_many(
        self, inputs: Tensor, case_params: Tensor, mask: Tensor, steps: int
    ) -> List[Tensor]:
        assert len(inputs.shape) == len(case_params.shape) + 3
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0)
            case_params = case_params.unsqueeze(0)
            mask = mask.unsqueeze(0)
        assert inputs.shape[0] == case_params.shape[0] == mask.shape[0]

        cur_frame = inputs
        preds = []
        for _ in range(steps):
            next_velocity = self.generate(
                inputs=cur_frame,
                case_params=case_params,
                mask=mask,
            )
            preds.append(next_velocity)
            cur_frame = cur_frame.clone()
            cur_frame[:, self.target_channel_indices] = next_velocity
        return preds
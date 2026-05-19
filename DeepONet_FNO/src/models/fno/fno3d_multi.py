from typing import Dict, List, Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from ..base_model import AutoCfdModel
from .fno3d import FnoBlock3d


class Fno3dMulti(AutoCfdModel):
    """
    Direct multi-step 3D FNO.

    Given one input frame, the model predicts `out_steps` future frames in a
    single forward pass. When `out_chan == 1`, the output shape is
    `(B, out_steps, D, H, W)`.
    """

    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        n_case_params: int,
        loss_fn: nn.Module,
        num_layers: int,
        out_steps: int = 20,
        modes1: int = 8,
        modes2: int = 8,
        modes3: int = 8,
        hidden_dim: int = 20,
        padding: Optional[int] = None,
    ):
        super().__init__(loss_fn)

        self.in_chan = in_chan
        self.out_chan = out_chan
        self.n_case_params = n_case_params
        self.num_layers = num_layers
        self.out_steps = out_steps
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.hidden_dim = hidden_dim
        self.padding = padding

        self.act_fn = nn.GELU()
        self.fc0 = nn.Conv3d(
            in_chan + 3 + 1 + n_case_params,
            self.hidden_dim,
            1,
            1,
            0,
        )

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
        self.fc2 = nn.Conv3d(128, self.out_chan * self.out_steps, 1, 1, 0)

    def _prepare_mask(
        self,
        mask: Optional[Tensor],
        batch_size: int,
        depth: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> Tensor:
        if mask is None:
            return torch.ones(
                (batch_size, 1, depth, height, width),
                dtype=torch.bool,
                device=device,
            )
        if mask.dim() == 4:
            mask = mask.unsqueeze(1)
        return mask.to(device=device, dtype=torch.bool)

    def _prepare_labels(self, labels: Tensor) -> Tensor:
        if labels.dim() == 6:
            if labels.shape[1] != self.out_steps:
                raise ValueError(
                    "Fno3dMulti expects labels shaped as "
                    "(B, out_steps, C, D, H, W) or (B, out_steps, D, H, W)."
                )
            if labels.shape[2] != self.out_chan:
                raise ValueError(
                    f"Expected labels channel size {self.out_chan}, got {labels.shape[2]}."
                )
            batch_size, _, _, depth, height, width = labels.shape
            return labels.reshape(
                batch_size,
                self.out_steps * self.out_chan,
                depth,
                height,
                width,
            )
        if labels.dim() == 5:
            if labels.shape[1] == self.out_steps * self.out_chan:
                return labels
            if self.out_chan == 1 and labels.shape[1] == self.out_steps:
                return labels
        raise ValueError(
            "Fno3dMulti expects labels shaped as (B, out_steps, D, H, W), "
            "(B, out_steps, C, D, H, W), or flattened as "
            "(B, out_steps * C, D, H, W)."
        )

    def forward(
        self,
        inputs: Tensor,
        case_params: Tensor,
        mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> Dict:
        batch_size, _, depth, height, width = inputs.shape

        mask = self._prepare_mask(
            mask,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            device=inputs.device,
        )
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

        if labels is not None:
            labels = self._prepare_labels(labels)
            new_mask = mask.expand(-1, preds.shape[1], -1, -1, -1)
            loss = self.loss_fn(preds=preds[new_mask], labels=labels[new_mask])
            return dict(
                preds=preds,
                labels=labels,
                mask=new_mask,
                loss=loss,
            )

        return dict(preds=preds)

    def get_coords(self, shape, device):
        bsz, _, size_d, size_h, size_w = shape
        grid_d = torch.linspace(0, 1, size_d, device=device, dtype=torch.float32)
        grid_d = grid_d.reshape(1, 1, size_d, 1, 1).repeat([bsz, 1, 1, size_h, size_w])
        grid_h = torch.linspace(0, 1, size_h, device=device, dtype=torch.float32)
        grid_h = grid_h.reshape(1, 1, 1, size_h, 1).repeat([bsz, 1, size_d, 1, size_w])
        grid_w = torch.linspace(0, 1, size_w, device=device, dtype=torch.float32)
        grid_w = grid_w.reshape(1, 1, 1, 1, size_w).repeat([bsz, 1, size_d, size_h, 1])
        return torch.cat([grid_d, grid_h, grid_w], dim=1)

    def generate(
        self,
        inputs: Tensor,
        case_params: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        outputs = self.forward(inputs=inputs, case_params=case_params, mask=mask)
        return outputs["preds"]

    def generate_many(
        self, inputs: Tensor, case_params: Tensor, mask: Tensor, steps: int
    ) -> List[Tensor]:
        if steps > self.out_steps:
            raise ValueError(
                f"Fno3dMulti predicts at most {self.out_steps} frames per forward pass, got {steps}."
            )
        assert len(inputs.shape) == len(case_params.shape) + 3
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0)
            case_params = case_params.unsqueeze(0)
            mask = mask.unsqueeze(0)
        assert inputs.shape[0] == case_params.shape[0] == mask.shape[0]

        block = self.generate(inputs=inputs, case_params=case_params, mask=mask)
        preds = []
        for step_idx in range(steps):
            start = step_idx * self.out_chan
            end = start + self.out_chan
            preds.append(block[:, start:end])
        return preds
# coding: utf8

"""
Contains the implementation of direct multi-step DeepONet for 3D.
"""

from itertools import product
from typing import List, Optional

import torch
from torch import nn, Tensor

from .ffn import Ffn
from .base_model import AutoCfdModel
from .act_fn import get_act_fn
from .loss import MseLoss


class AutoDeepONet3DMulti(AutoCfdModel):
    """
    Direct multi-step DeepONet for 3D CFD.

    Unlike the autoregressive variant, this model predicts a block of future
    frames for one selected channel in a single forward pass.
    """

    def __init__(
        self,
        branch_dim: int,
        trunk_dim: int,
        loss_fn: MseLoss,
        channel: int,
        out_steps: int = 20,
        num_label_samples: int = 1000,
        branch_depth: int = 4,
        trunk_depth: int = 4,
        width: int = 100,
        act_name="relu",
        act_norm: bool = False,
        act_on_output: bool = False,
    ):
        super().__init__(loss_fn)
        self.branch_dim = branch_dim
        self.trunk_dim = trunk_dim
        self.channel = channel
        self.out_steps = out_steps
        self.branch_depth = branch_depth
        self.trunk_depth = trunk_depth
        self.width = width
        self.act_name = act_name
        self.act_norm = act_norm
        self.act_on_output = act_on_output
        self.num_label_samples = num_label_samples

        act_fn = get_act_fn(act_name, act_norm)
        self.branch_dims = [branch_dim] + [width] * branch_depth
        self.trunk_dims = [trunk_dim] + [width] * trunk_depth
        self.branch_net = Ffn(
            self.branch_dims,
            act_fn=act_fn,
            act_on_output=act_on_output,
        )
        self.trunk_net = Ffn(self.trunk_dims, act_fn=act_fn)
        self.branch_step_proj = nn.Linear(width, width * out_steps)
        self.trunk_step_proj = nn.Linear(width, width * out_steps)
        self.bias = nn.Parameter(torch.zeros(out_steps))  # type: ignore[arg-type]

    def _prepare_mask(
        self,
        mask: Optional[Tensor],
        batch_size: int,
        height: int,
        width: int,
        depth: int,
        device: torch.device,
    ) -> Tensor:
        if mask is None:
            return torch.ones(
                (batch_size, 1, height, width, depth),
                dtype=torch.bool,
                device=device,
            )
        if mask.dim() == 4:
            mask = mask.unsqueeze(1)
        return mask.to(device=device, dtype=torch.bool)

    def _reshape_full_grid(
        self,
        tensor: Tensor,
        batch_size: int,
        height: int,
        width: int,
        depth: int,
    ) -> Tensor:
        return tensor.contiguous().view(
            batch_size,
            self.out_steps,
            height,
            width,
            depth,
        )

    def _prepare_labels(self, labels: Tensor) -> Tensor:
        if labels.dim() == 6:
            if labels.shape[1] == self.out_steps:
                if labels.shape[2] == 1:
                    return labels[:, :, 0]
                return labels[:, :, self.channel]
            raise ValueError(
                "AutoDeepONet3DMulti expects labels shaped as "
                "(B, out_steps, C, H, W, D) or (B, out_steps, H, W, D)."
            )
        if labels.dim() == 5 and labels.shape[1] == self.out_steps:
            return labels
        raise ValueError(
            "AutoDeepONet3DMulti expects multi-step labels shaped as "
            "(B, out_steps, H, W, D) or (B, out_steps, C, H, W, D)."
        )

    def forward(
        self,
        inputs: Tensor,
        case_params: Tensor,
        labels: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        query_idxs: Optional[Tensor] = None,
    ):
        batch_size, _, height, width, depth = inputs.shape
        mask = self._prepare_mask(
            mask,
            batch_size=batch_size,
            height=height,
            width=width,
            depth=depth,
            device=inputs.device,
        )

        inputs = inputs[:, self.channel]
        flat_inputs = inputs.view(batch_size, -1)
        flat_inputs = torch.cat([flat_inputs, case_params], dim=1)
        x_branch = self.branch_net(flat_inputs)

        if query_idxs is None:
            query_idxs = torch.tensor(
                list(product(range(height), range(width), range(depth))),
                dtype=torch.long,
                device=flat_inputs.device,
            )

        size = torch.tensor([height, width, depth], device=query_idxs.device)
        x_trunk = (query_idxs.float() - size / 2) / size
        x_trunk = self.trunk_net(x_trunk)

        x_branch = self.branch_step_proj(x_branch).view(
            batch_size, self.out_steps, self.width
        )
        x_trunk = self.trunk_step_proj(x_trunk).view(
            query_idxs.shape[0], self.out_steps, self.width
        )
        preds = torch.einsum("bsw,qsw->bqs", x_branch, x_trunk)
        preds = preds + self.bias.view(1, 1, self.out_steps)

        residuals = inputs[
            :, query_idxs[:, 0], query_idxs[:, 1], query_idxs[:, 2]
        ]
        preds = preds + residuals.unsqueeze(-1)
        preds = preds.permute(0, 2, 1)

        point_mask = mask[
            :, 0, query_idxs[:, 0], query_idxs[:, 1], query_idxs[:, 2]
        ].unsqueeze(1)
        point_mask = point_mask.expand(-1, self.out_steps, -1)
        is_full_grid = query_idxs.shape[0] == height * width * depth

        if labels is not None:
            labels = self._prepare_labels(labels)
            labels = labels[
                :, :, query_idxs[:, 0], query_idxs[:, 1], query_idxs[:, 2]
            ]
            loss = self.loss_fn(labels=labels[point_mask], preds=preds[point_mask])
            if is_full_grid:
                preds = self._reshape_full_grid(
                    preds, batch_size, height, width, depth
                )
                labels = self._reshape_full_grid(
                    labels, batch_size, height, width, depth
                )
                mask = mask.expand(-1, self.out_steps, -1, -1, -1)
                return dict(preds=preds, labels=labels, mask=mask, loss=loss)
            return dict(preds=preds, labels=labels, mask=point_mask, loss=loss)

        if is_full_grid:
            preds = self._reshape_full_grid(preds, batch_size, height, width, depth)
        return dict(preds=preds)

    def generate(
        self, inputs: Tensor, case_params: Tensor, mask: Tensor
    ) -> Tensor:
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0)
        if case_params.dim() == 1:
            case_params = case_params.unsqueeze(0)
        if mask.dim() == 4:
            mask = mask.unsqueeze(0)

        _, _, height, width, depth = inputs.shape
        query_idxs = torch.tensor(
            list(product(range(height), range(width), range(depth))),
            dtype=torch.long,
            device=inputs.device,
        )
        preds = self.forward(
            inputs,
            case_params=case_params,
            query_idxs=query_idxs,
            mask=mask,
        )["preds"]
        return preds

    def generate_many(
        self, inputs: Tensor, case_params: Tensor, mask: Tensor, steps: int
    ) -> List[Tensor]:
        assert len(inputs.shape) == len(case_params.shape) + 3
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0)
            case_params = case_params.unsqueeze(0)
            mask = mask.unsqueeze(0)
        assert inputs.shape[0] == case_params.shape[0]

        preds = []
        cur_frame = inputs
        remaining = steps
        while remaining > 0:
            block = self.generate(
                inputs=cur_frame,
                case_params=case_params,
                mask=mask,
            )
            take = min(remaining, self.out_steps)
            for step_idx in range(take):
                preds.append(block[:, step_idx : step_idx + 1])
            cur_frame = block[:, take - 1 : take]
            remaining -= take
        return preds
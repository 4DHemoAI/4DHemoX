import bisect
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import lmdb
import numpy as np
import torch

from .base import CfdAutoDataset
from .utils import load_json


class BloodFlowAutoDataset(CfdAutoDataset):
    def __init__(
        self,
        params_root: str,
        lmdb_dir: str,
        case_id_and_time_range_list: List[str],
        delta_time: float,
        num_rows: int,
        num_cols: int,
        num_depth: int,
        mean: list,
        std: list,
        out_steps: int = 1,
        output_indices: Optional[Sequence[int]] = None,
    ):
        self.lmdb_dir = lmdb_dir
        self.mean = mean
        self.std = std
        self.out_steps = out_steps
        self.output_indices = tuple(output_indices) if output_indices is not None else None

        self.data_list = []

        for case_id, time_range in case_id_and_time_range_list:
            params = load_json(os.path.join(params_root, f"{case_id}.json"))
            timestamps = sorted(params["max_inlets"].keys(), key=lambda x: float(x))
            timestamps_float = [float(_) for _ in timestamps]
            start = bisect.bisect_left(timestamps_float, time_range[0])
            end = bisect.bisect_right(timestamps_float, time_range[1])
            timestamps = timestamps[start:end]

            step_size = max(int(delta_time / params["delta_time"]), 1)
            max_output_offset = step_size * out_steps
            if len(timestamps) <= max_output_offset:
                continue

            for input_idx in range(len(timestamps) - max_output_offset):
                input_timestamp = timestamps[input_idx]
                output_timestamps = [
                    timestamps[input_idx + step_size * step]
                    for step in range(1, out_steps + 1)
                ]
                self.data_list.append(
                    {
                        "input_key": f"{case_id}/{input_timestamp}",
                        "output_keys": [
                            f"{case_id}/{output_timestamp}"
                            for output_timestamp in output_timestamps
                        ],
                        "mask_key": case_id,
                        "pad_rows": num_rows - params["h"],
                        "pad_cols": num_cols - params["w"],
                        "pad_depth": num_depth - params["d"],
                        "h": params["h"],
                        "w": params["w"],
                        "d": params["d"],
                        "params": {
                            "h": params["h"] * params["voxel_size"],
                            "w": params["w"] * params["voxel_size"],
                            "d": params["d"] * params["voxel_size"],
                            "voxel_size": params["voxel_size"],
                            "delta_time": params["delta_time"],
                            "viscosity": params["viscosity"],
                            "density": params["density"],
                            "max_inlet": params["max_inlets"][input_timestamp],
                        },
                    }
                )

        self.txn = None

    def init_lmdb(self):
        env = lmdb.open(self.lmdb_dir, readonly=True, create=False, lock=False)
        self.txn = env.begin(buffers=True)

    def __getitem__(self, idx: int):
        if self.txn is None:
            self.init_lmdb()

        data = self.data_list[idx]
        h, w, d = data["h"], data["w"], data["d"]
        mask = np.frombuffer(self.txn.get(f"{data['mask_key']}/mask".encode("utf-8")), dtype=np.bool).copy().reshape(h, w, d)
        feature_names = ["p", "u", "v", "w"]
        if self.output_indices is None:
            output_feature_indices = range(len(feature_names))
        else:
            output_feature_indices = self.output_indices

        inputs = []
        output_frames = []
        for i, feature_name in enumerate(feature_names):
            input = np.frombuffer(
                self.txn.get(f"{data['input_key']}/fluid/{feature_name}".encode("utf-8")), dtype=np.float64
            ).copy().reshape(h, w, d)
            input[mask] = (input[mask] - self.mean[i]) / self.std[i]
            inputs.append(input)

        for output_key in data["output_keys"]:
            outputs = []
            for feature_idx in output_feature_indices:
                feature_name = feature_names[feature_idx]
                output = np.frombuffer(
                    self.txn.get(f"{output_key}/fluid/{feature_name}".encode("utf-8")), dtype=np.float64
                ).copy().reshape(h, w, d)
                output[mask] = (output[mask] - self.mean[feature_idx]) / self.std[feature_idx]
                outputs.append(output)
            output_frames.append(np.stack(outputs, axis=0))

        inputs = np.stack(inputs, axis=0)
        if self.out_steps == 1:
            outputs = output_frames[0]
        else:
            outputs = np.stack(output_frames, axis=0)

        inputs = np.pad(
            inputs,
            ((0, 0), (0, data["pad_rows"]), (0, data["pad_cols"]), (0, data["pad_depth"])),
            mode="constant",
            constant_values=0,
        )
        if self.out_steps == 1:
            outputs = np.pad(
                outputs,
                ((0, 0), (0, data["pad_rows"]), (0, data["pad_cols"]), (0, data["pad_depth"])),
                mode="constant",
                constant_values=0,
            )
        else:
            outputs = np.pad(
                outputs,
                (
                    (0, 0),
                    (0, 0),
                    (0, data["pad_rows"]),
                    (0, data["pad_cols"]),
                    (0, data["pad_depth"]),
                ),
                mode="constant",
                constant_values=0,
            )
        mask = np.pad(
            mask.astype(np.bool)[np.newaxis, ...],
            ((0, 0), (0, data["pad_rows"]), (0, data["pad_cols"]), (0, data["pad_depth"])),
            mode="constant",
            constant_values=0,
        )

        params = {k: torch.tensor(v, dtype=torch.float32) for k, v in data["params"].items()}
        inputs = torch.tensor(inputs, dtype=torch.float32)
        outputs = torch.tensor(outputs, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.bool)

        return inputs, outputs, mask, params

    def __len__(self):
        return len(self.data_list)


def get_blood_auto_datasets(
    data_dir: Path,
    subset_name: str,
    num_rows: int,
    num_cols: int,
    num_depth: int,
    mean: list,
    std: list,
    delta_time: float,
    split_type: str,
    out_steps: int = 1,
    output_indices: Optional[Sequence[int]] = None,
) -> Tuple[BloodFlowAutoDataset, BloodFlowAutoDataset, BloodFlowAutoDataset]:
    data_dir = data_dir / subset_name
    print(data_dir)
    with open(data_dir) as fr:
        meta = json.load(fr)
    train_data = BloodFlowAutoDataset(
        meta["params_root"],
        meta["lmdb_dir"],
        meta["train"],
        delta_time,
        num_rows,
        num_cols,
        num_depth,
        mean,
        std,
        out_steps=out_steps,
        output_indices=output_indices,
    )
    dev_data = BloodFlowAutoDataset(
        meta["params_root"],
        meta["lmdb_dir"],
        meta["dev"],
        delta_time,
        num_rows,
        num_cols,
        num_depth,
        mean,
        std,
        out_steps=out_steps,
        output_indices=output_indices,
    )
    test_data = BloodFlowAutoDataset(
        meta["params_root"],
        meta["lmdb_dir"],
        meta["test"],
        delta_time,
        num_rows,
        num_cols,
        num_depth,
        mean,
        std,
        out_steps=out_steps,
        output_indices=output_indices,
    )
    return train_data, dev_data, test_data

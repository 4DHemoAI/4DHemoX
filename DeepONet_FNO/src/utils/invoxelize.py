import json
import os

import torch
import numpy as np
from tqdm import tqdm


def save_data(pt_index):
    voxel_size = 0.001
    with open(f'./paraview_p_pred_{pt_index:08}.csv', "w") as fw:
        fw.write("nodenumber     x-coordinate     y-coordinate     z-coordinate         pressure\n")
        for pred_index, pred in enumerate(preds[0]):
            x, y, z = indices[pred_index] * voxel_size
            fw.write(f'{pred_index + 1:10}  {x:.9E}  {y:.9E}  {z:.9E}  {pred:.9E}\n')
    with open(f'./paraview_p_label_{pt_index:08}.csv', "w") as fw:
        fw.write("nodenumber     x-coordinate     y-coordinate     z-coordinate         pressure\n")
        for label_index, label in enumerate(labels[0]):
            x, y, z = indices[label_index] * voxel_size
            fw.write(f'{label_index + 1:10}  {x:.9E}  {y:.9E}  {z:.9E}  {label:.9E}\n')


def voxelize(coords_and_features, voxel_size, bounds):
    # 分离坐标和特征
    coords = coords_and_features[:, 1:4]  # 1-4列为坐标
    features = coords_and_features[:, [4, 6, 7, 8]]  # 4, 6, 7, 8列为特征向量

    # 计算包含所有点的最小长方体的边界
    if bounds is None:
        min_bound = np.min(coords, axis=0)
        max_bound = np.max(coords, axis=0)
    else:
        min_bound, max_bound = bounds
    assert isinstance(max_bound, np.ndarray) and isinstance(max_bound, np.ndarray)

    # 计算长方体的尺寸
    bbox_size = max_bound - min_bound

    assert isinstance(voxel_size, (int, float)), voxel_size
    voxel_size = (voxel_size, voxel_size, voxel_size)

    # 计算网格形状
    h, w, d = (np.ceil(bbox_size / voxel_size).astype(np.int64) + 1).tolist()

    # 初始化体素特征数组
    voxel_features = np.zeros((h, w, d, features.shape[-1]))
    voxel_count = np.zeros((h, w, d), dtype=np.int64)

    # 计算每个点所在的体素索引
    voxel_indices = ((coords - min_bound) / voxel_size).astype(np.int64)

    # 确保索引在有效范围内
    voxel_indices[:, 0] = np.clip(voxel_indices[:, 0], 0, h - 1)
    voxel_indices[:, 1] = np.clip(voxel_indices[:, 1], 0, w - 1)
    voxel_indices[:, 2] = np.clip(voxel_indices[:, 2], 0, d - 1)

    # 累加每个体素内的特征向量
    for i, (x, y, z) in enumerate(voxel_indices):
        voxel_features[x, y, z] += features[i]
        voxel_count[x, y, z] += 1

    # 计算均值（避免除以零）
    voxel_mask = voxel_count > 0
    voxel_features[voxel_mask] /= voxel_count[voxel_mask][:, np.newaxis]

    # velocity_magnitude = np.linalg.norm(frame[:, 6:9], 2, axis=1)
    # diff = np.abs(frame[:, 5] - velocity_magnitude) / (velocity_magnitude + 1e-10)

    return voxel_features, voxel_count, voxel_mask, (min_bound, max_bound)


def load_coordinates(raw_path):
    with open(raw_path) as fr:
        coordinates = np.array([[float(___) for ___ in __.split()[1:4]] for _, __ in enumerate(fr) if _ != 0])
    return coordinates


def load_data(pd_root, pd_dir, pd_index):
    channel_index = 0 if "auto_deeponet_3d" in pd_dir else 4

    indices = torch.load(os.path.join(pd_root, pd_dir, f"c{channel_index}/test/save/indices/{pd_index:08d}.pt"), map_location='cpu')

    with open(os.path.join(pd_root, pd_dir, f"c0/test_args.json")) as fr:
        test_args = json.load(fr)
    mean = torch.tensor(test_args["mean"]).reshape((-1, 1))
    std = torch.tensor(test_args["std"]).reshape((-1, 1))
    voxelized_data = torch.zeros((test_args["num_rows"], test_args["num_cols"], test_args["num_depth"], 5))

    if "auto_deeponet_3d" in pd_dir:
        data = []
        for channel_index in range(4):
            data.append(torch.load(os.path.join(pd_root, pd_dir, f"c{channel_index}/test/save/preds/{pd_index:08d}.pt"), map_location='cpu'))
        data = torch.cat(data, dim=0)
    elif "fno3d" in pd_dir:
        data = torch.load(os.path.join(pd_root, pd_dir, f"c4/test/save/preds/{pd_index:08d}.pt"), map_location='cpu')
    else:
        raise ValueError
    data = data * std + mean
    data = torch.cat((data, torch.norm(data[-3:], dim=0, keepdim=True)), dim=0)

    voxelized_data[indices] = data
    return voxelized_data


def worker(gt_root, pd_root, save_root, gt_dir, gt_index, pd_dir, pd_index, step_index):
    gt_filename = f"{gt_index + step_index * 5:03d}"
    gt_filename = f"{gt_filename[:-2]}.{gt_filename[-2:]}"
    coordinates = load_coordinates(os.path.join(gt_root, gt_dir, f"fluid-{gt_filename}"))
    load_data(pd_root, pd_dir, pd_index + step_index)


def main():
    gt_root = "blood/raw/0.00345"
    pd_root = "blood/result"
    save_root = "./invoxelize"

    gt_dir = "LCCA/297304"
    gt_index = 5
    pd_dir = "time_ica/auto_deeponet_3d"
    pd_index = 0

    mode = "single"

    if mode == "single":
        worker(gt_root, pd_root, save_root, gt_dir, gt_index, pd_dir, pd_index, 0)
    elif mode == "multi":
        for step_index in range(20):
            worker(gt_root, pd_root, save_root, gt_dir, gt_index, pd_dir, pd_index, step_index)
    else:
        raise ValueError


if __name__ == "__main__":
    main()

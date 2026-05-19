import os
import json
import torch
import pickle
import hashlib
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from pathlib import Path
from collections import defaultdict
import pyvista as pv

from config import NP_FLOAT_ACCURACY, TORCH_FLOAT_ACCURACY

def numpy_to_tensor(numpy_array, dtype=TORCH_FLOAT_ACCURACY):
    tensor = torch.tensor(numpy_array, dtype=dtype)
    return tensor

def zero_score_normalize(data, mean, std, eps=1e-12):
    normalized_data = (data - mean) / (std + eps)
    return normalized_data

def zero_score_denormalize(data, mean, std):
    return data * std + mean

def fps(coord, k):
    N = coord.shape[0]
    if N <= k:
        return np.arange(N)

    # 计算点云中心
    center = np.mean(coord, axis=0)

    # 找到距离中心最近的点作为初始点
    start_idx = np.argmin(np.linalg.norm(coord - center, axis=1))
    selected = [start_idx]

    # 初始化所有点到已选点的距离为无穷大
    dists = np.full(N, np.inf)

    for _ in range(1, k):
        last_selected = coord[selected[-1]]
        dist_to_last = np.linalg.norm(coord - last_selected, axis=1)
        dists = np.minimum(dists, dist_to_last)
        next_idx = np.argmax(dists)
        selected.append(next_idx)

    return np.sort(np.array(selected))

def build_path(base_dir, viscosities=None, parts=None, cases=None):
    """
    返回数据结构字典：
    key: 粘度系数（文件夹名）
    value: 该粘度系数下所有 “粘度系数-部位-案例号” 的相对路径列表

    参数：
    - base_dir: str 根目录路径（默认当前目录）
    - viscosities: list[str] 指定的粘度系数列表（可选）
    - parts: list[str] 指定的部位列表（可选）
    - cases: list[str] 指定的案例号列表（可选）
    """
    result = {}

    # 遍历粘度系数层
    for viscosity in os.listdir(base_dir):
        viscosity_path = os.path.join(base_dir, viscosity)
        if not os.path.isdir(viscosity_path):
            continue
        if viscosities and viscosity not in viscosities:
            continue

        paths = []

        # 遍历部位层
        for part in os.listdir(viscosity_path):
            part_path = os.path.join(viscosity_path, part)
            if not os.path.isdir(part_path):
                continue
            if parts and part not in parts:
                continue

            # 遍历案例号层
            for case in os.listdir(part_path):
                case_path = os.path.join(part_path, case)
                if not os.path.isdir(case_path):
                    continue
                if cases and case not in cases:
                    continue

                paths.append(case_path)

        if paths:
            result[viscosity] = paths

    return result

def frame_partition(frame_begin, frame_end, frame_interval, proportion):
    # 生成帧索引（顺序）
    frame_index = np.arange(frame_begin, frame_end, frame_interval)
    # frame_index = frame_index[:-1]  # 去掉最后一个元素
    
    # 第一步：按顺序划分 train+val : test
    total_len = len(frame_index)
    split_point = int((proportion["train"] + proportion["val"]) * total_len)
    train_val_index = frame_index[:split_point]
    test_frame_index = frame_index[split_point:]
    
    # 第二步：在 train+val 内随机划分 train : val
    shuffled_indices = np.random.permutation(len(train_val_index))
    split_train = int(proportion["train"] / (proportion["train"] + proportion["val"]) * len(train_val_index))
    train_frame_index = train_val_index[shuffled_indices[:split_train]]
    val_frame_index = train_val_index[shuffled_indices[split_train:]]
    
    return frame_index, train_frame_index, val_frame_index, test_frame_index

def init_data_param(
    structure,
    file_prefix,
    frame_index,
    train_frame_index,
    point_sample_num
):
    cache_file = "init_data_cache.pkl"

    # ---- 读取缓存 ----
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "rb") as f:
                cache = pickle.load(f)
            print(f"[init_data_param] 读取缓存成功：{cache_file}")
            return (
                cache["time_norm"],
                cache["coord_norm"],
                cache["pressure_norm"],
                cache["velocity_norm"],
                cache["sampled_point_dict"],
            )
        except Exception as e:
            print(f"[init_data_param] 读取缓存失败，将重新计算。原因：{e}")

    # ---- time（保持原逻辑）----
    time_mean = np.mean(frame_index)
    time_std = np.std(frame_index)
    time_norm = {"mean": time_mean, "std": time_std}

    # ---- 汇总案例目录 ----
    all_case_dirs = []
    for _, paths in structure.items():
        for p in paths:
            all_case_dirs.append(p)

    # ---- 每个案例做一次 FPS（在第一训练帧上）并记录部位/案例名 ----
    sampled_point_dict = {}
    recorded_cases = set()

    for case_dir_abs in all_case_dirs:
        rel_path = case_dir_abs.replace("\\", "/")
        parts = rel_path.split("/")
        part_name, case_name = parts[-2], parts[-1]
        key = (part_name, case_name)
        if key in recorded_cases:
            print(f"Skipping duplicate case: {part_name}/{case_name}")
            continue
        recorded_cases.add(key)

        first_i = train_frame_index[0]
        first_frame_path = os.path.join(case_dir_abs, file_prefix + f"{first_i:.2f}")
        frame0 = pd.read_csv(first_frame_path, sep=r"\s+", header=0, dtype=object).to_numpy().astype(NP_FLOAT_ACCURACY)
        coord0 = frame0[:, 1:4]

        if point_sample_num > coord0.shape[0]:
            raise ValueError(f"Points less than sampling number in {first_frame_path}")

        sampled_point_index = fps(coord0, point_sample_num)
        sampled_point_dict[key] = sampled_point_index

    # ---- 第一遍：均值 ----
    total_frames = 0
    coord_mean_sum = np.zeros(3, dtype=NP_FLOAT_ACCURACY)
    pressure_mean_sum = np.zeros(1, dtype=NP_FLOAT_ACCURACY)
    velocity_mean_sum = np.zeros(3, dtype=NP_FLOAT_ACCURACY)

    for case_dir_abs in all_case_dirs:
        rel_path = case_dir_abs.replace("\\", "/")
        parts = rel_path.split("/")
        part_name, case_name = parts[-2], parts[-1]
        sampled_idx = sampled_point_dict[(part_name, case_name)]
        for i in train_frame_index:
            frame_path = os.path.join(case_dir_abs, file_prefix + f"{i:.2f}")
            frame = pd.read_csv(frame_path, sep=r"\s+", header=0, dtype=object).to_numpy().astype(NP_FLOAT_ACCURACY)
            frame = frame[sampled_idx]

            coord_mean_sum += np.mean(frame[:, 1:4], axis=0)
            pressure_mean_sum += np.mean(frame[:, 4:5], axis=0)
            velocity_mean_sum += np.mean(frame[:, 6:9], axis=0)
            total_frames += 1

    coord_mean = coord_mean_sum / total_frames
    pressure_mean = pressure_mean_sum / total_frames
    velocity_mean = velocity_mean_sum / total_frames

    # ---- 第二遍：标准差 ----
    coord_mean_sqr = np.zeros(3, dtype=NP_FLOAT_ACCURACY)
    pressure_mean_sqr = np.zeros(1, dtype=NP_FLOAT_ACCURACY)
    velocity_mean_sqr = np.zeros(3, dtype=NP_FLOAT_ACCURACY)

    for case_dir_abs in all_case_dirs:
        rel_path = case_dir_abs.replace("\\", "/")
        parts = rel_path.split("/")
        part_name, case_name = parts[-2], parts[-1]
        sampled_idx = sampled_point_dict[(part_name, case_name)]
        for i in train_frame_index:
            frame_path = os.path.join(case_dir_abs, file_prefix + f"{i:.2f}")
            frame = pd.read_csv(frame_path, sep=r"\s+", header=0, dtype=object).to_numpy().astype(NP_FLOAT_ACCURACY)
            frame = frame[sampled_idx]

            coord_mean_sqr += np.mean(np.square(frame[:, 1:4] - coord_mean), axis=0)
            pressure_mean_sqr += np.mean(np.square(frame[:, 4:5] - pressure_mean), axis=0)
            velocity_mean_sqr += np.mean(np.square(frame[:, 6:9] - velocity_mean), axis=0)

    coord_std = np.sqrt(coord_mean_sqr / total_frames)
    pressure_std = np.sqrt(pressure_mean_sqr / total_frames)
    velocity_std = np.sqrt(velocity_mean_sqr / total_frames)

    coord_norm = {"mean": coord_mean, "std": coord_std}
    pressure_norm = {"mean": pressure_mean, "std": pressure_std}
    velocity_norm = {"mean": velocity_mean, "std": velocity_std}

    # ---- 写入缓存 ----
    try:
        cache = {
            "time_norm": time_norm,
            "coord_norm": coord_norm,
            "pressure_norm": pressure_norm,
            "velocity_norm": velocity_norm,
            "sampled_point_dict": sampled_point_dict,
        }
        with open(cache_file, "wb") as f:
            pickle.dump(cache, f)
        print(f"[init_data_param] 已保存缓存：{cache_file}")
    except Exception as e:
        print(f"[init_data_param] 写入缓存失败：{e}")

    return time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict

def build_dataloader(base_dir, file_prefix, frame_begin, frame_end, frame_interval, proportion, batch_size, sample_num, viscosities, parts, cases):

    path_dict = build_path(base_dir=base_dir, viscosities=viscosities, parts=parts, cases=cases)
    frame_index, train_frame_index, val_frame_index, test_frame_index = frame_partition(frame_begin, frame_end, frame_interval, proportion)
    time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict = init_data_param(path_dict, file_prefix, frame_index, train_frame_index, sample_num)

    test_dataset = CFDDataset(time_norm, coord_norm, velocity_norm, sample_num, "test")

    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=2, prefetch_factor=4, persistent_workers=True, pin_memory=True)

    return test_dataloader

def list_data(root_path):
    """
    读取并生成数据列表 [(case, dir, frame), ...]
    
    Args:
        root_path (str): 数据根目录，默认为 "/mnt/data0/raw_data/4DDATA"
        
    Returns:
        list: 包含元组的列表，格式为 (case_id, flowfield_path, frame_idx)
    """
    dataset = []
    
    # 检查根目录是否存在
    if not os.path.exists(root_path):
        print(f"Warning: Root path '{root_path}' does not exist.")
        return dataset

    # 获取根目录下的所有子目录（即 case 文件夹）
    # 使用 sorted 保证顺序一致
    subdirs = sorted(os.listdir(root_path))
    
    for subdir in subdirs:
        case_full_path = os.path.join(root_path, subdir)
        
        # 确保只处理文件夹
        if os.path.isdir(case_full_path):
            # 1. 获取 case ID (仅保留前3个字符，例如 "A01")
            case_id = subdir[:3]
            
            # 2. 构建 flowfield 固定路径
            flowfield_dir = os.path.join(case_full_path, "flowfield")
            
            # 3. 生成 frame (0-18)
            for cur_frame in range(1):
                # 构建元组并加入列表
                # 格式: (case, dir, frame)
                for k in range(1, 20):
                    tar_frame = cur_frame + k
                    if tar_frame > 19:
                        break
                    item = (case_id, flowfield_dir, cur_frame, tar_frame)
                    dataset.append(item)
                
    return dataset

def read_vtk(file_path: str) -> np.ndarray:
    """
    读取VTK文件，计算单元中心(Cell Centers)坐标，并与Cell中的globalVelocity合并。
    
    Args:
        file_path (str): vtk文件的绝对路径
        
    Returns:
        np.ndarray: 形状为 (20429, 6) 的数组 [x_center, y_center, z_center, Vx, Vy, Vz]
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件未找到: {file_path}")

    # 1. 读取原始网格
    mesh = pv.read(file_path)
    
    # 验证数据是否存在
    if 'globalVelocity' not in mesh.cell_data:
        raise ValueError("在 CellData 中未找到 'globalVelocity'。")

    # 2. 计算单元中心 (核心步骤)
    # 这会生成一个新的点云对象，其中的点是原网格各个单元的几何中心
    # 原来的 CellData 会自动转换成这个新对象的 PointData
    centers_mesh = mesh.cell_centers()
    
    # 3. 获取中心点坐标 (N, 3) -> 对应你的 20429 个点
    xyz_centers = centers_mesh.points
    
    # 4. 获取速度数据 (N, 3)
    # 在 cell_centers() 生成的对象中，数据可以通过字典方式直接访问
    velocity = centers_mesh['globalVelocity']
    
    # 5. 合并为 (N, 6)
    result = np.hstack((xyz_centers, velocity))
    
    return result

def all_fps(index, sample_num):
    cases = set()
    all_selected_index = {}

    for case_id, flowfield_dir, frame_idx, tar_frame_idx in index:
        if case_id in cases:
            continue
        cases.add(case_id)

        frame = read_vtk(os.path.join(flowfield_dir, f"vel_{frame_idx:03d}.vtk"))
        coord = frame[:, 0:3]
        selected_index = fps(coord, sample_num)

        all_selected_index[case_id] = selected_index

    return all_selected_index

intervals = {
    "A01": 45.45,
    "A02": 47.6,
    "A03": 54.55,
    "A04": 53.25,
    "B01": 34.35,
    "B02": 46.35,
    "B03": 41.25,
    "B04": 49.45,
    "B05": 37.05,
    "B06": 51.7,
    "B07": 45.25,
    "B08": 36.15,
    "B09": 52.65,
    "B10": 35.7,
    "B11": 43.05,
    "B12": 42.05,
    "B13": 45.65,
    "B14": 40.9,
    "B15": 46.15,
    "B16": 36.75,
    "B17": 49.45,
    "B18": 46.6,
    "B19": 48.9,
    "B20": 38.25,
    "B21": 40.35,
    "B22": 37.95,
    "B23": 34.75,
    "B24": 41.45,
    "B25": 51.7,
    "B26": 50.0,
    "B27": 43.05,
    "B28": 41.1,
    "B29": 53.25,
    "B30": 37.2,
    "B31": 49.2,
    "B32": 43.5,
    "B33": 57.7,
    "B34": 45.45,
    "B35": 47.6,
    "B36": 41.65,
    "B37": 46.15,
    "B38": 41.1,
    "B39": 45.65,
    "B40": 61.2,
}

class CFDDataset(Dataset):
    def __init__(self, time_norm, coord_norm, velocity_norm, sample_num, dataset_type):
        self.time_norm = time_norm
        self.coord_norm = coord_norm
        self.velocity_norm = velocity_norm
        self.dataset_type = dataset_type

        self._index = list_data(os.path.join('/', 'mnt', 'data0', 'raw_data', '4DDATA'))
        self.all_selected_index = all_fps(self._index, sample_num)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        case_str, flowfield_dir, cur_f, tar_f = self._index[idx]

        cur_frame_path  = os.path.join(flowfield_dir, f"vel_{cur_f:03d}.vtk")
        tar_frame_path = os.path.join(flowfield_dir, f"vel_{tar_f:03d}.vtk")

        cur_frame  = read_vtk(cur_frame_path)
        tar_frame = read_vtk(tar_frame_path)

        selected_index = self.all_selected_index[case_str]
        cur_frame = cur_frame[selected_index]
        tar_frame = tar_frame[selected_index]

        coord         = cur_frame[:, 0:3]   # x, y, z
        cur_velocity  = cur_frame[:, 3:6]
        tar_velocity = tar_frame[:, 3:6]

        cur_time = np.full((cur_frame.shape[0], 1), cur_f * intervals[case_str] / 1000, NP_FLOAT_ACCURACY)
        tar_time = np.full((cur_frame.shape[0], 1), tar_f * intervals[case_str] / 1000, NP_FLOAT_ACCURACY)

        coord = zero_score_normalize(coord, self.coord_norm["mean"], self.coord_norm["std"])
        cur_time = zero_score_normalize(cur_time, self.time_norm["mean"], self.time_norm["std"])
        tar_time = zero_score_normalize(tar_time, self.time_norm["mean"], self.time_norm["std"])

        cur_velocity = zero_score_normalize(cur_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])
        if self.dataset_type != "test":
            tar_velocity = zero_score_normalize(tar_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])
        
        coord_t        = numpy_to_tensor(coord)
        cur_time_t         = numpy_to_tensor(cur_time)
        tar_time_t         = numpy_to_tensor(tar_time)
        cur_velocity_t = numpy_to_tensor(cur_velocity)
        tar_velocity_t = numpy_to_tensor(tar_velocity)

        viscosity = torch.tensor([1060.], dtype=TORCH_FLOAT_ACCURACY)

        return viscosity, coord_t, cur_time_t, tar_time_t, cur_velocity_t, tar_velocity_t
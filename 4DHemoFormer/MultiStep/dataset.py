import os
import json
import torch
import pickle
import hashlib
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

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

# def build_dataloader(base_dir, file_prefix, frame_begin, frame_end, frame_interval, proportion, batch_size, sample_num, viscosities, parts, cases):

#     path_dict = build_path(base_dir=base_dir, viscosities=viscosities, parts=parts, cases=cases)
#     frame_index, train_frame_index, val_frame_index, test_frame_index = frame_partition(frame_begin, frame_end, frame_interval, proportion)
#     time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict = init_data_param(path_dict, file_prefix, frame_index, train_frame_index, sample_num)

#     train_dataset = CFDDataset(path_dict, file_prefix, frame_interval, train_frame_index, "train",
#         time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
#     )
#     val_dataset = CFDDataset(path_dict, file_prefix, frame_interval, val_frame_index, "val",
#         time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
#     )
#     test_dataset = CFDDataset(path_dict, file_prefix, frame_interval, test_frame_index, "test",
#         time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
#     )

#     train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=2, prefetch_factor=4, persistent_workers=True, pin_memory=True)
#     val_dataloader = DataLoader(val_dataset, batch_size=batch_size, num_workers=2, prefetch_factor=4, persistent_workers=True, pin_memory=True)
#     test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=2, prefetch_factor=4, persistent_workers=True, pin_memory=True)

#     return train_dataloader, val_dataloader, test_dataloader

# class CFDDataset(Dataset):
#     def __init__(self, path_dict, file_prefix, frame_interval, frame_index, dataset_type,
#         time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
#     ):
#         self.path_dict = path_dict
#         self.file_prefix = file_prefix
#         self.frame_interval = frame_interval
#         self.frame_index = frame_index
#         self.dataset_type = dataset_type

#         self.time_norm = time_norm
#         self.coord_norm = coord_norm
#         self.pressure_norm = pressure_norm
#         self.velocity_norm = velocity_norm

#         self.sampled_point_dict = sampled_point_dict

#         # 预展开索引，但不读数据（不预加载）
#         # 每个样本是 (viscosity_str, case_dir, part_name, case_name, frame_value)
#         self._index = []
#         for visc_str, case_dirs in self.path_dict.items():
#             for case_dir in case_dirs:
#                 # 解析部位与案例名（目录末两级）
#                 parts = os.path.normpath(case_dir).split(os.sep)
#                 if len(parts) < 2:
#                     raise ValueError(f"Expect '.../part_name/case_name', got: {case_dir}")
#                 part_name, case_name = parts[-2], parts[-1]

#                 for fi in self.frame_index:
#                     self._index.append((visc_str, case_dir, part_name, case_name, fi))

#     def __len__(self):
#         return len(self._index)

#     def _read_frame_csv(self, path):
#         # 与单案例保持一致的读取方式
#         return pd.read_csv(path, sep=r"\s+", header=0, dtype=object)\
#                  .to_numpy().astype(NP_FLOAT_ACCURACY)

#     def __getitem__(self, idx):
#         visc_str, case_dir, part_name, case_name, cur_f = self._index[idx]
#         next_f = cur_f + float(self.frame_interval)

#         cur_frame_path  = os.path.join(case_dir, self.file_prefix + f"{cur_f:.2f}")
#         next_frame_path = os.path.join(case_dir, self.file_prefix + f"{next_f:.2f}")

#         cur_frame  = self._read_frame_csv(cur_frame_path)
#         next_frame = self._read_frame_csv(next_frame_path)

#         # 采样点索引（按 (part_name, case_name) 查）
#         sp_idx = self.sampled_point_dict.get((part_name, case_name), None)
#         if sp_idx is not None:
#             cur_frame  = cur_frame[sp_idx]
#             next_frame = next_frame[sp_idx]

#         # ---- 列位切片（如与你数据不一致，这里改切片） ----
#         coord         = cur_frame[:, 1:4]   # x, y, z
#         cur_pressure  = cur_frame[:, 4:5]
#         cur_velocity  = cur_frame[:, 6:9]

#         next_pressure = next_frame[:, 4:5]
#         next_velocity = next_frame[:, 6:9]

#         # time 列（常数列，值为当前帧编号）
#         cur_time = np.full((cur_frame.shape[0], 1), cur_f, NP_FLOAT_ACCURACY)

#         # 归一化
#         cur_time = zero_score_normalize(cur_time, self.time_norm["mean"], self.time_norm["std"])
#         coord = zero_score_normalize(coord, self.coord_norm["mean"], self.coord_norm["std"])

#         cur_pressure = zero_score_normalize(cur_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])
#         if self.dataset_type != "test":
#             next_pressure = zero_score_normalize(next_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])

#         cur_velocity = zero_score_normalize(cur_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])
#         if self.dataset_type != "test":
#             next_velocity = zero_score_normalize(next_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])

#         # 打包张量
#         time_t         = numpy_to_tensor(cur_time)
#         coord_t        = numpy_to_tensor(coord)
#         cur_pressure_t = numpy_to_tensor(cur_pressure)
#         cur_velocity_t = numpy_to_tensor(cur_velocity)
#         next_pressure_t= numpy_to_tensor(next_pressure)
#         next_velocity_t= numpy_to_tensor(next_velocity)

#         # 黏度系数（从 key 的字符串转 float）
#         viscosity = torch.tensor([float(visc_str)], dtype=TORCH_FLOAT_ACCURACY)

#         # 返回内容：包含你需要的 viscosity 与 coord
#         return viscosity, coord_t, time_t, cur_pressure_t, cur_velocity_t, next_pressure_t, next_velocity_t

import torch
from torch.utils.data import DataLoader, SubsetRandomSampler

def build_dataloader(base_dir, file_prefix, frame_begin, frame_end, frame_interval,
                     proportion, batch_size, sample_num, viscosities, parts, cases,
                     sample_ratio=0.1):

    path_dict = build_path(base_dir=base_dir, viscosities=viscosities, parts=parts, cases=cases)
    frame_index, train_frame_index, val_frame_index, test_frame_index = frame_partition(
        frame_begin, frame_end, frame_interval, proportion
    )
    time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict = init_data_param(
        path_dict, file_prefix, frame_index, train_frame_index, sample_num
    )

    train_dataset = CFDDataset(
        path_dict, file_prefix, frame_interval, train_frame_index, "train",
        time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
    )
    val_dataset = CFDDataset(
        path_dict, file_prefix, frame_interval, val_frame_index, "val",
        time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict
    )
    test_dataset = CFDDataset(
        path_dict, file_prefix, frame_interval, np.array([9.0]), "test",
        time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict, end=10.0
    )

    # ---------- 关键修改：随机采样 10% 的样本 ----------
    # train
    num_train = len(train_dataset)
    train_subset_size = max(1, int(num_train * sample_ratio))
    train_indices = torch.randperm(num_train)[:train_subset_size]
    train_sampler = SubsetRandomSampler(train_indices)

    # val
    num_val = len(val_dataset)
    val_subset_size = max(1, int(num_val * sample_ratio))
    val_indices = torch.randperm(num_val)[:val_subset_size]
    val_sampler = SubsetRandomSampler(val_indices)
    # ---------------------------------------------

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,    # 使用 sampler，而不是 shuffle
        num_workers=2,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=2,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
    )

    # test 仍然用全量数据
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        num_workers=2,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        shuffle=False,           # 一般 test 不需要随机
    )

    return train_dataloader, val_dataloader, test_dataloader

class CFDDataset(Dataset):
    def __init__(
        self,
        path_dict,
        file_prefix,
        frame_interval,
        frame_index,
        dataset_type,
        time_norm,
        coord_norm,
        pressure_norm,
        velocity_norm,
        sampled_point_dict,
        end=9.0  # 新增：向后采样的终止帧（最大时间）
    ):
        self.path_dict = path_dict
        self.file_prefix = file_prefix
        self.frame_interval = frame_interval
        self.frame_index = frame_index
        self.dataset_type = dataset_type

        self.time_norm = time_norm
        self.coord_norm = coord_norm
        self.pressure_norm = pressure_norm
        self.velocity_norm = velocity_norm

        self.sampled_point_dict = sampled_point_dict
        self.end = float(end)

        # 预展开索引，但不读数据（不预加载）
        # 每个样本是 (viscosity_str, case_dir, part_name, case_name, cur_f, tar_f)
        # 规则：对每个 cur_f，向后最多 20 * frame_interval，但 tar_f 不超过 end
        self._index = []
        for visc_str, case_dirs in self.path_dict.items():
            for case_dir in case_dirs:
                # 解析部位与案例名（目录末两级）
                parts = os.path.normpath(case_dir).split(os.sep)
                if len(parts) < 2:
                    raise ValueError(f"Expect '.../part_name/case_name', got: {case_dir}")
                part_name, case_name = parts[-2], parts[-1]

                for fi in self.frame_index:
                    cur_f = float(fi)
                    # 向后最多 20 个 interval
                    for k in range(1, 21):
                        tar_f = cur_f + k * float(self.frame_interval)
                        if tar_f > self.end:
                            break
                        self._index.append(
                            (visc_str, case_dir, part_name, case_name, cur_f, tar_f)
                        )

    def __len__(self):
        return len(self._index)

    def _read_frame_csv(self, path):
        # 与单案例保持一致的读取方式
        return (
            pd.read_csv(path, sep=r"\s+", header=0, dtype=object)
            .to_numpy()
            .astype(NP_FLOAT_ACCURACY)
        )

    def __getitem__(self, idx):
        visc_str, case_dir, part_name, case_name, cur_f, tar_f = self._index[idx]

        cur_frame_path = os.path.join(case_dir, self.file_prefix + f"{cur_f:.2f}")
        tar_frame_path = os.path.join(case_dir, self.file_prefix + f"{tar_f:.2f}")

        cur_frame = self._read_frame_csv(cur_frame_path)
        tar_frame = self._read_frame_csv(tar_frame_path)

        sp_idx = self.sampled_point_dict.get((part_name, case_name), None)
        if sp_idx is not None:
            cur_frame = cur_frame[sp_idx]
            tar_frame = tar_frame[sp_idx]

        coord        = cur_frame[:, 1:4]
        cur_pressure = cur_frame[:, 4:5]
        cur_velocity = cur_frame[:, 6:9]

        tar_pressure = tar_frame[:, 4:5]
        tar_velocity = tar_frame[:, 6:9]

        n_pts = cur_frame.shape[0]

        # === 修改开始：分别构造 cur_time / tar_time（形状都是 (n_pts, 1)） ===
        cur_time = np.full((n_pts, 1), cur_f, dtype=NP_FLOAT_ACCURACY)
        tar_time = np.full((n_pts, 1), tar_f, dtype=NP_FLOAT_ACCURACY)

        # 分别归一化（mean/std 仍复用同一套 time_norm）
        cur_time = zero_score_normalize(cur_time, self.time_norm["mean"], self.time_norm["std"])
        tar_time = zero_score_normalize(tar_time, self.time_norm["mean"], self.time_norm["std"])
        # === 修改结束 ===

        coord = zero_score_normalize(coord, self.coord_norm["mean"], self.coord_norm["std"])

        cur_pressure = zero_score_normalize(cur_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])
        if self.dataset_type != "test":
            tar_pressure = zero_score_normalize(tar_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])

        cur_velocity = zero_score_normalize(cur_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])
        if self.dataset_type != "test":
            tar_velocity = zero_score_normalize(tar_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])

        # 打包张量
        cur_time_t     = numpy_to_tensor(cur_time)
        tar_time_t     = numpy_to_tensor(tar_time)
        coord_t        = numpy_to_tensor(coord)
        cur_pressure_t = numpy_to_tensor(cur_pressure)
        cur_velocity_t = numpy_to_tensor(cur_velocity)
        tar_pressure_t = numpy_to_tensor(tar_pressure)
        tar_velocity_t = numpy_to_tensor(tar_velocity)

        viscosity = torch.tensor([float(visc_str)], dtype=TORCH_FLOAT_ACCURACY)

        # 返回：把 time_t 替换成 cur_time_t, tar_time_t
        return (
            viscosity,
            coord_t,
            cur_time_t,
            tar_time_t,
            cur_pressure_t,
            cur_velocity_t,
            tar_pressure_t,
            tar_velocity_t,
        )


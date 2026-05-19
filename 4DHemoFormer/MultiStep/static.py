import os
import numpy as np
import pandas as pd

NP_FLOAT_ACCURACY = np.float64

viscosities = ["0.00345"]
parts = ["VA"]
cases = [
    "182701",
    "297304",
    "342137",
    "342498",
    "342605",
    "342681",
    "342845",
    "342865",
    "342878",
    "342898",
    "342907",
    "342995",
    "343175",
    "343219",
    "343232",
    "lzd",
    "pml",
    "wwf",
    "ysq",
]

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

def read_frame_csv(path):
    # 与单案例保持一致的读取方式
    return (
        pd.read_csv(path, sep=r"\s+", header=0, dtype=object)
        .to_numpy()
        .astype(NP_FLOAT_ACCURACY)
    )

path_dict = build_path(base_dir=os.path.join('/', 'mnt', 'data0', 'raw_data'), viscosities=viscosities, parts=parts, cases=cases)

nodes_count = 0
cases_count = 0
for visc_str, case_dirs in path_dict.items():
            for case_dir in case_dirs:
                frame_path = os.path.join(case_dir, "fluid-0.05")
                frame = read_frame_csv(frame_path)
                nodes_count += frame.shape[0]
                cases_count += 1

print(nodes_count / cases_count)
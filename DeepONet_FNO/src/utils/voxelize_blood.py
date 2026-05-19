import json
import os

import lmdb
import numpy as np
from tqdm import tqdm


def load(filepath):
    with open(filepath) as fr:
        data = np.array([[float(___) for ___ in __.split()] for _, __ in enumerate(fr) if _ != 0])
    return data


def voxelize(coords_and_features, voxel_size, bounds):
    # 分离坐标和特征
    coords = coords_and_features[:, 1:4]  # 1-4列为坐标
    # features = coords_and_features[:, [4, 6, 7, 8]]  # 4, 6, 7, 8列为特征向量

    # 计算包含所有点的最小长方体的边界
    if bounds is None:
        min_bound = np.min(coords, axis=0)
        max_bound = np.max(coords, axis=0)
    # else:
    #     min_bound, max_bound = bounds
    # assert isinstance(max_bound, np.ndarray) and isinstance(max_bound, np.ndarray)

    # # 计算长方体的尺寸
    # bbox_size = max_bound - min_bound

    # assert isinstance(voxel_size, (int, float)), voxel_size
    # voxel_size = (voxel_size, voxel_size, voxel_size)

    # # 计算网格形状
    # h, w, d = (np.ceil(bbox_size / voxel_size).astype(np.int64) + 1).tolist()

    # # 初始化体素特征数组
    # voxel_features = np.zeros((h, w, d, features.shape[-1]))
    # voxel_count = np.zeros((h, w, d), dtype=np.int64)

    # # 计算每个点所在的体素索引
    # voxel_indices = ((coords - min_bound) / voxel_size).astype(np.int64)

    # # 确保索引在有效范围内
    # voxel_indices[:, 0] = np.clip(voxel_indices[:, 0], 0, h - 1)
    # voxel_indices[:, 1] = np.clip(voxel_indices[:, 1], 0, w - 1)
    # voxel_indices[:, 2] = np.clip(voxel_indices[:, 2], 0, d - 1)

    # # 累加每个体素内的特征向量
    # for i, (x, y, z) in enumerate(voxel_indices):
    #     voxel_features[x, y, z] += features[i]
    #     voxel_count[x, y, z] += 1

    # # 计算均值（避免除以零）
    # voxel_mask = voxel_count > 0
    # voxel_features[voxel_mask] /= voxel_count[voxel_mask][:, np.newaxis]

    # # velocity_magnitude = np.linalg.norm(frame[:, 6:9], 2, axis=1)
    # # diff = np.abs(frame[:, 5] - velocity_magnitude) / (velocity_magnitude + 1e-10)

    # return voxel_features, voxel_count, voxel_mask, (min_bound, max_bound)
    return min_bound, max_bound


def get_timestamps(data_dir, prefix, delta_time):
    filenames = [_ for _ in os.listdir(data_dir) if _.startswith(prefix)]
    filenames = sorted(filenames, key=lambda x: float(x.split("-")[-1]))
    delta_time_int = int(delta_time * 100)
    assert delta_time_int / 100 == delta_time, delta_time
    timestamps = [f"{_:03d}" for _ in range(delta_time_int, 1000 + delta_time_int, delta_time_int)]
    timestamps = [f"{_[:-2]}.{_[-2:]}" for _ in timestamps]
    assert filenames[: len(timestamps)] == [f"{prefix}{_}" for _ in timestamps], os.path.join(data_dir, prefix)
    return timestamps


def worker(data_root, save_root, lmdb_writer, viscosity, part, case_name, voxel_size, delta_time):
    data_dir = os.path.join(data_root, viscosity, part, case_name)
    params_save_path = os.path.join(save_root, "params", viscosity, part, f"{case_name}.json")
    if os.path.isfile(params_save_path):
        print(f"{params_save_path} already exists")
        return
    os.makedirs(os.path.dirname(os.path.abspath(params_save_path)), exist_ok=True)

    timestamps = get_timestamps(data_dir, "fluid-", delta_time)
    assert timestamps == get_timestamps(data_dir, "inlet-", delta_time)

    fluid_masks = []
    fluid_hists = {}
    max_inlets = {}

    min_bounds = []
    max_bounds = []
    for timestamp in tqdm(timestamps):
        fluid = load(os.path.join(data_dir, f"fluid-{timestamp}"))
        # inlet = load(os.path.join(data_dir, f"inlet-{timestamp}"))
        # fluid_features, fluid_count, fluid_mask, bounds = voxelize(fluid, voxel_size, None)
        min_bound, max_bound = voxelize(fluid, voxel_size, None)
        min_bounds.append(min_bound)
        max_bounds.append(max_bound)
        # inlet_features, _, inlet_mask, _ = voxelize(inlet, voxel_size, bounds)
        # fluid_masks.append(fluid_mask)
        # for i, feature_name in enumerate(["p", "u", "v", "w"]):
        #     lmdb_writer.put(
        #         os.path.join(viscosity, part, case_name, timestamp, "fluid", feature_name).encode("utf-8"),
        #         fluid_features[..., i].astype(np.float64).tobytes(),
        #     )
        #     lmdb_writer.put(
        #         os.path.join(viscosity, part, case_name, timestamp, "inlet", feature_name).encode("utf-8"),
        #         inlet_features[..., i].astype(np.float64).tobytes(),
        #     )

        # fluid_hist, fluid_bin_edges = np.histogram(fluid_count, bins=range(0, fluid_count.max() + 1), density=True)
        # fluid_hists[timestamp] = {_: __ for _, __ in zip(fluid_bin_edges.tolist(), fluid_hist.tolist())}
        # max_inlets[timestamp] = np.max(np.linalg.norm(inlet_features[inlet_mask][:, [1, 2, 3]], ord=2, axis=-1)).item()

    # fluid_masks = np.stack(fluid_masks, axis=0)
    # lmdb_writer.put(
    #     os.path.join(viscosity, part, case_name, "mask").encode("utf-8"),
    #     np.sum(fluid_masks, axis=0).astype(np.bool).tobytes(),
    # )

    with open(params_save_path, "w") as fw:
        t, h, w, d = fluid_masks.shape
        json.dump(
            {
                "density": 1060,
                "viscosity": float(viscosity),
                "start_time": float(timestamps[0]),
                "end_time": float(timestamps[-1]),
                "delta_time": delta_time,
                "voxel_size": voxel_size,
                "t": t,
                "h": h,
                "w": w,
                "d": d,
                "max_inlets": max_inlets,
                "hists": fluid_hists,
            },
            fw,
            ensure_ascii=False,
            indent=4,
        )


def main():
    voxel_size = 0.001
    delta_time = 0.05

    data_root = "blood/raw"
    save_root = f"blood/processed/{voxel_size}"
    os.makedirs(save_root, exist_ok=True)

    for viscosity in sorted(os.listdir(data_root), key=lambda x: float(x)):
        for part in sorted(os.listdir(os.path.join(data_root, viscosity))):
            for case_name in sorted(os.listdir(os.path.join(data_root, viscosity, part))):
                if os.path.join(viscosity, part, case_name) == "0.00345/LICA/342865":
                    continue
                with lmdb.open(os.path.join(save_root, "data"), map_size=1099511627776).begin(
                    write=True
                ) as lmdb_writer:
                    worker(data_root, save_root, lmdb_writer, viscosity, part, case_name, voxel_size, delta_time)


if __name__ == "__main__":
    main()

import argparse
import pickle
from pathlib import Path
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def zero_score_normalize(data, mean, std, eps=1e-12):
    return (data - mean) / (std + eps)


def zero_score_denormalize(data, mean, std):
    return data * std + mean


def fps(coord, k):
    point_count = coord.shape[0]
    if point_count <= k:
        return np.arange(point_count)

    center = np.mean(coord, axis=0)
    start_idx = np.argmin(np.linalg.norm(coord - center, axis=1))
    selected = [start_idx]
    distances = np.full(point_count, np.inf)

    for _ in range(1, k):
        last_selected = coord[selected[-1]]
        distance_to_last = np.linalg.norm(coord - last_selected, axis=1)
        distances = np.minimum(distances, distance_to_last)
        next_idx = np.argmax(distances)
        selected.append(next_idx)

    return np.sort(np.array(selected))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=SCRIPT_DIR.parent / "vel_000.csv")
    parser.add_argument("--model-path", type=Path, default=SCRIPT_DIR / "output" / "model-2026-01-23-15-38-29-42-0042.pth")
    parser.add_argument("--cache-path", type=Path, default=SCRIPT_DIR / "init_data_cache.pkl")
    parser.add_argument("--output-csv", type=Path, default=SCRIPT_DIR / "output" / "vel_000_pred.csv")
    parser.add_argument("--input-npz", type=Path, default=SCRIPT_DIR / "output" / "vel_000_nttt_input.npz")
    parser.add_argument("--sample-num", type=int, default=1000)
    parser.add_argument("--time-sec", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--input-dim", type=int, default=3)
    parser.add_argument("--output-dim", type=int, default=3)
    parser.add_argument("--coords-size", type=int, default=4)
    parser.add_argument("--layer-num", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--filter-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser.parse_args()


def load_csv(csv_path: Path) -> np.ndarray:
    array = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.shape[1] != 6:
        raise ValueError(f"{csv_path} 应为 6 列: x,y,z,vx,vy,vz，当前形状为 {array.shape}")
    return array


def load_cache(cache_path: Path):
    with cache_path.open("rb") as file_obj:
        return pickle.load(file_obj)


def prepare_inputs(array: np.ndarray, cache: dict, sample_num: int, time_sec: float):
    raw_coord = array[:, 0:3]
    raw_velocity = array[:, 3:6]

    sampled_index = fps(raw_coord, sample_num)
    sampled_coord = raw_coord[sampled_index]
    sampled_velocity = raw_velocity[sampled_index]

    coord = zero_score_normalize(sampled_coord, cache["coord_norm"]["mean"], cache["coord_norm"]["std"])
    cur_time = np.full((sampled_coord.shape[0], 1), time_sec, dtype=np.float64)
    cur_time = zero_score_normalize(cur_time, cache["time_norm"]["mean"], cache["time_norm"]["std"])
    cur_velocity = zero_score_normalize(sampled_velocity, cache["velocity_norm"]["mean"], cache["velocity_norm"]["std"])

    return sampled_index, sampled_coord, sampled_velocity, coord, cur_time, cur_velocity


def load_model(args, device):
    try:
        import torch
        from model import TransformerEncoder
    except ImportError as exc:
        raise ImportError("运行该脚本需要先安装 torch 和 torchgpipe。") from exc

    torch_device = torch.device(device)
    devices = [torch_device]
    model = TransformerEncoder(
        devices=devices,
        input_size=args.input_dim,
        output_size=args.output_dim,
        coords_size=args.coords_size,
        n_layers=args.layer_num,
        hidden_size=args.hidden_dim,
        filter_size=args.filter_dim,
        dropout_rate=args.dropout,
    )

    state_dict = torch.load(args.model_path, map_location=torch_device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model, torch, torch_device


def infer(model, torch_module, torch_device, coord, cur_time, cur_velocity, cache):
    coord_t = torch_module.tensor(coord, dtype=torch_module.float32, device=torch_device).unsqueeze(0)
    time_t = torch_module.tensor(cur_time, dtype=torch_module.float32, device=torch_device).unsqueeze(0)
    velocity_t = torch_module.tensor(cur_velocity, dtype=torch_module.float32, device=torch_device).unsqueeze(0)

    with torch_module.no_grad():
        outputs = model(velocity_t, torch_module.cat([coord_t, time_t], dim=-1))

    pred_velocity = outputs.squeeze(0).cpu().numpy()
    pred_velocity = zero_score_denormalize(
        pred_velocity,
        cache["velocity_norm"]["mean"],
        cache["velocity_norm"]["std"],
    )
    return coord_t.cpu().numpy(), time_t.cpu().numpy(), velocity_t.cpu().numpy(), pred_velocity


def save_outputs(output_csv: Path, input_npz: Path, sampled_index, sampled_coord, sampled_velocity, coord_t, time_t, velocity_t, pred_velocity):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    input_npz.parent.mkdir(parents=True, exist_ok=True)

    pred_array = np.hstack([sampled_coord, pred_velocity])
    np.savetxt(
        output_csv,
        pred_array,
        delimiter=",",
        fmt="%.10g",
        header="x,y,z,pred_vx,pred_vy,pred_vz",
        comments="",
    )

    np.savez(
        input_npz,
        sampled_index=sampled_index,
        raw_coord=sampled_coord,
        raw_velocity=sampled_velocity,
        model_coord=coord_t,
        model_time=time_t,
        model_cur_velocity=velocity_t,
    )


def main():
    args = parse_args()
    input_csv = args.input_csv.resolve()
    model_path = args.model_path.resolve()
    cache_path = args.cache_path.resolve()
    output_csv = args.output_csv.resolve()
    input_npz = args.input_npz.resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_csv}")
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not cache_path.exists():
        raise FileNotFoundError(f"归一化缓存不存在: {cache_path}")

    array = load_csv(input_csv)
    cache = load_cache(cache_path)

    sampled_index, sampled_coord, sampled_velocity, coord, cur_time, cur_velocity = prepare_inputs(
        array,
        cache,
        args.sample_num,
        args.time_sec,
    )

    device_name = args.device
    model, torch_module, torch_device = load_model(args, device_name)
    coord_t, time_t, velocity_t, pred_velocity = infer(
        model,
        torch_module,
        torch_device,
        coord,
        cur_time,
        cur_velocity,
        cache,
    )

    save_outputs(
        output_csv,
        input_npz,
        sampled_index,
        sampled_coord,
        sampled_velocity,
        coord_t,
        time_t,
        velocity_t,
        pred_velocity,
    )

    print(f"input_csv={input_csv}")
    print(f"output_csv={output_csv}")
    print(f"input_npz={input_npz}")
    print(f"sampled_points={len(sampled_index)}")
    print(f"time_sec={args.time_sec}")


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    print(f"代码执行耗时: {end_time - start_time:.4f} 秒")

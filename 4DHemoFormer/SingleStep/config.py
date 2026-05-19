import os
import torch
import argparse
import numpy as np

NP_FLOAT_ACCURACY = np.float64
TORCH_FLOAT_ACCURACY = torch.float32

viscosities = ["0.00345"]
parts = ["LCCA", "RCCA"]
# parts = ["LECA", "RECA"]
# parts = ["LICA", "RICA"]
# parts = ["VA"]
cases = [
    "182701",
    "297304",
    "342137",
    "342498",
    "342605",
    "342681",
    "342845",
    "342865",
    # "342878",
    "342898",
    "342907",
    "342995",
    # "343175",
    "343219",
    # "343232",
    "lzd",
    "pml",
    # "wwf",
    "ysq",
]
# cases = [
#     "342878",
#     "343175",
#     "343232",
#     "wwf",
# ]

def init_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--base_dir', type=str, default=os.path.join('/', 'mnt', 'data0', 'raw_data'))
    parser.add_argument('--output_dir', type=str, default=os.path.join(".", "output"))
    parser.add_argument('--file_prefix', type=str, default="fluid-")
    parser.add_argument('--frame_interval', type=float, default=0.05)
    parser.add_argument('--frame_begin', type=float, default=0.05)
    # parser.add_argument('--frame_end', type=float, default=1.)
    parser.add_argument('--frame_end', type=float, default=10.)

    parser.add_argument('--train_proportion', type=float, default=0.8)
    parser.add_argument('--val_proportion', type=float, default=0.1)
    parser.add_argument('--test_proportion', type=float, default=0.1)
    # parser.add_argument('--voxel_size', type=float, default=1/256)

    # parser.add_argument('--epoches', type=int, default=1)
    parser.add_argument('--epoches', type=int, default=100)
    parser.add_argument('--test_per_epochs', type=int, default=25)
    parser.add_argument('--start_epoch_name', type=str, default="")
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--layer_num', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--lambda_data', type=float, default=1.)
    parser.add_argument('--lambda_physics', type=float, default=1.)

    parser.add_argument('--fluid_density', type=float, default=1060)
    # parser.add_argument('--fluid_viscosity_co', type=float, default=0.00345)

    parser.add_argument('--input_dim', type=int, default=4)
    parser.add_argument('--output_dim', type=int, default=4)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--filter_dim', type=int, default=1024)
    parser.add_argument('--sample_num', type=int, default=10000)

    # parser.add_argument('--gpu_num', type=int, default=0)
    parser.add_argument('--gpu_num', type=int, default=1)
    parser.add_argument('--gpu_id', type=int, default=0)

    parser.add_argument('--random_seed', type=int, default=27)
    opt = parser.parse_args()

    return opt
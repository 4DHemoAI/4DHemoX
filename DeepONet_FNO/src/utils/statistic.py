import json
import os

import lmdb
import numpy as np


def main():
    data_root = "blood/processed/0.001"
    params_root = os.path.join(data_root, "params")
    viscosity_list = ["0.00345"]
    part_list = [
        "LCCA",
        "RCCA",
        "LECA",
        "RECA",
        "LICA",
        "RICA",
        "VA",
    ]
    case_id_list = [
        os.path.splitext(os.path.join(_, __, ___))[0]
        for _ in viscosity_list
        for __ in part_list
        for ___ in os.listdir(os.path.join(params_root, _, __))
    ]
    print("\n".join(case_id_list))
    max_h = 0
    max_w = 0
    max_d = 0
    mean_list = []
    std_list = []
    with lmdb.open(os.path.join(data_root, "data"), readonly=True, create=False, lock=False).begin(
        buffers=True
    ) as lmdb_reader:
        for feature_name in ["p", "u", "v", "w"]:
            flatten_feature_list = []
            for case_id in case_id_list:
                with open(os.path.join(params_root, f"{case_id}.json")) as fr:
                    params = json.load(fr)
                for timestamp in params["max_inlets"].keys():
                    h, w, d = params["h"], params["w"], params["d"]
                    max_h = max(max_h, h)
                    max_w = max(max_w, w)
                    max_d = max(max_d, d)
                    feature = np.frombuffer(
                        lmdb_reader.get(f"{case_id}/{timestamp}/fluid/{feature_name}".encode("utf-8")), dtype=np.float64
                    ).reshape(h, w, d)
                    mask = np.frombuffer(lmdb_reader.get(f"{case_id}/mask".encode("utf-8")), dtype=np.bool).reshape(
                        h, w, d
                    )
                    flatten_feature_list.append(feature[mask])
            flatten_feature_list = np.concatenate(flatten_feature_list)
            mean_list.append(np.mean(flatten_feature_list).item())
            std_list.append(np.std(flatten_feature_list).item())
    print(mean_list)
    print(std_list)
    print(f"{max_h} {max_w} {max_d}")


if __name__ == "__main__":
    main()

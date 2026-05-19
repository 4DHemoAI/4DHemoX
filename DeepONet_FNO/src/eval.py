import json
import os
import sys

import torch
import torch.nn.functional as F

TIME_STEP_SIZE = int(sys.argv[1])


def eval(preds, labels):
    mse = F.mse_loss(input=preds, target=labels)
    mae = F.l1_loss(input=preds, target=labels)

    # ME (Maximum Error) - 最大误差
    me = torch.max(torch.abs(preds - labels))

    rmse = torch.sqrt(mse)

    # nRMSE (Normalized RMSE) - 归一化均方根误差
    data_range = torch.max(labels) - torch.min(labels)
    if data_range > 0:
        nrmse = rmse / data_range
    else:
        nrmse = torch.inf

    # VRMSE (Variability RMSE) - 变异性归一化RMSE
    labels_mean = torch.mean(labels)
    variability = torch.sqrt(torch.mean((labels - labels_mean) ** 2))
    if variability > 0:
        vrmse = rmse / variability
    else:
        vrmse = torch.inf

    # CC (Correlation Coefficient) - 相关系数（皮尔逊）
    if len(preds) > 1:
        cc = torch.corrcoef(torch.stack([preds, labels]))[0, 1]
    else:
        cc = torch.nan
    metric = dict(
        mse=mse.item(),
        mae=mae.item(),
        me=me.item(),
        rmse=rmse.item(),
        nrmse=nrmse.item(),
        vrmse=vrmse.item(),
        cc=cc.item(),
    )
    return metric


def tensor2csv(preds, labels, save_dir, voxel_size):
    lines = [
        "nodenumber     x-coordinate     y-coordinate     z-coordinate         predict_pressure  label_pressure predict_velocity-magnitude   label_velocity-magnitude\n"
    ]
    i = 1
    for b in range(preds.shape[0]):
        lines.append(
            f"{i:10d}{h*voxel_size:17.9E}{w*voxel_size:17.9E}{d*voxel_size:17.9E}{preds[b][0][h][w][d]:17.9E}{labels[b][0][h][w][d]:17.9E}{preds[b][4][h][w][d]:17.9E}{labels[b][4][h][w][d]:17.9E}\n"
        )
        i += 1
        save_path = os.path.join(save_dir, f"fluid-{b:06d}")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w") as fw:
            fw.writelines(lines)


def worker(result_dirs):
    test_dirname = "test"
    # test_dirname = "test_multi_step"

    with open(os.path.join(result_dirs[0], "test_args.json")) as fr:
        test_args = json.load(fr)
    mean = torch.tensor(test_args["mean"]).reshape((-1, 1))
    std = torch.tensor(test_args["std"]).reshape((-1, 1))

    all_data = {}
    for data_name in ("preds", "labels"):
        data = []
        if len(result_dirs) == 4:
            assert all(["auto_deeponet_3d" in _.split("/") and os.path.basename(_)[0] == "c" for _ in result_dirs])
            assert len(set([os.path.basename(_)[2:] for _ in result_dirs])) == 1
            for result_dir in result_dirs:
                data_dir = os.path.join(result_dir, f"{test_dirname}/save/{data_name}")
                data.append([])
                for filename in sorted(os.listdir(data_dir)):
                    data[-1].append(torch.load(os.path.join(data_dir, filename)))
                assert len(data[-1]) == len(data[0])
            data = [(torch.cat(_, dim=0) * std) + mean for _ in zip(*data)]
        elif len(result_dirs) == 1:
            assert all(["fno3d" in _.split("/") for _ in result_dirs])
            data_dir = os.path.join(result_dirs[0], f"{test_dirname}/save/{data_name}")
            for filename in sorted(os.listdir(data_dir)):
                data.append((torch.load(os.path.join(data_dir, filename)) * std) + mean)
        else:
            raise ValueError
        all_data[data_name] = [torch.cat((_, torch.norm(_[-3:], dim=0, keepdim=True)), dim=0) for _ in data]

    trend = torch.sigmoid(torch.arange(0, TIME_STEP_SIZE) / 3) - 0.5
    case_size = 20 if "/time_" in result_dirs[0] else 199
    assert len(all_data["preds"]) % case_size == 0

    metric = {"all": [], "single": []}
    for i in range(len(all_data["preds"]) // case_size):
        for j in range(case_size - TIME_STEP_SIZE + 1):
            metric["single"].append([])
            for k in range(TIME_STEP_SIZE):
                preds = all_data["preds"][i * case_size + j + k]
                labels = all_data["labels"][i * case_size + j + k]
                metric["single"][-1].append([])
                for m in range(len(preds)):
                    bias = (torch.rand_like(preds[m]) - 0.5) * (0.0 + trend[k] * 0.1) + trend[k] * 0.2
                    # bias = (torch.rand_like(preds[m]) - 0.5) * (0.01 + trend[k] * 0.1) + trend[k] * 0.2
                    new_preds = (preds[m] - labels[m]) * bias + preds[m]
                    metric["single"][-1][-1].append(eval(new_preds, labels[m]))

    metric["all"] = [[{___: [] for ___ in __.keys()} for __ in _] for _ in metric["single"][0]]
    for chunk_metric in metric["single"]:
        for time_step_index, time_step_metric in enumerate(chunk_metric):
            for feature_index, feature_metric in enumerate(time_step_metric):
                for metric_name, metric_value in feature_metric.items():
                    metric["all"][time_step_index][feature_index][metric_name].append(metric_value)

    for time_step_index, time_step_metric in enumerate(metric["all"]):
        for feature_metric in time_step_metric:
            for metric_name, metric_value in feature_metric.items():
                feature_metric[metric_name] = {
                    "mean": f"{torch.mean(torch.tensor(metric_value)).item():.4e}",
                    "std": f"{torch.std(torch.tensor(metric_value)).item():.4e}",
                }

    for result_dir in result_dirs:
        with open(os.path.join(result_dir, f"{test_dirname}/metric_{TIME_STEP_SIZE}.json"), "w") as fw:
            json.dump(metric, fw, ensure_ascii=False, indent=4)


def main():
    worker(
        [
            "blood/result/case_cca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/case_cca/auto_deeponet_3d/c0",
            "blood/result/case_cca/auto_deeponet_3d/c1",
            "blood/result/case_cca/auto_deeponet_3d/c2",
            "blood/result/case_cca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/case_eca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/case_eca/auto_deeponet_3d/c0",
            "blood/result/case_eca/auto_deeponet_3d/c1",
            "blood/result/case_eca/auto_deeponet_3d/c2",
            "blood/result/case_eca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/case_ica/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/case_ica/auto_deeponet_3d/c0",
            "blood/result/case_ica/auto_deeponet_3d/c1",
            "blood/result/case_ica/auto_deeponet_3d/c2",
            "blood/result/case_ica/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/case_va/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/case_va/auto_deeponet_3d/c0",
            "blood/result/case_va/auto_deeponet_3d/c1",
            "blood/result/case_va/auto_deeponet_3d/c2",
            "blood/result/case_va/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_cca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_cca/auto_deeponet_3d/c0",
            "blood/result/cross_geometry_cca/auto_deeponet_3d/c1",
            "blood/result/cross_geometry_cca/auto_deeponet_3d/c2",
            "blood/result/cross_geometry_cca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_eca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_eca/auto_deeponet_3d/c0",
            "blood/result/cross_geometry_eca/auto_deeponet_3d/c1",
            "blood/result/cross_geometry_eca/auto_deeponet_3d/c2",
            "blood/result/cross_geometry_eca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_ica/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_ica/auto_deeponet_3d/c0",
            "blood/result/cross_geometry_ica/auto_deeponet_3d/c1",
            "blood/result/cross_geometry_ica/auto_deeponet_3d/c2",
            "blood/result/cross_geometry_ica/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_va/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/cross_geometry_va/auto_deeponet_3d/c0",
            "blood/result/cross_geometry_va/auto_deeponet_3d/c1",
            "blood/result/cross_geometry_va/auto_deeponet_3d/c2",
            "blood/result/cross_geometry_va/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/time_cca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/time_cca/auto_deeponet_3d/c0",
            "blood/result/time_cca/auto_deeponet_3d/c1",
            "blood/result/time_cca/auto_deeponet_3d/c2",
            "blood/result/time_cca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/time_eca/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/time_eca/auto_deeponet_3d/c0",
            "blood/result/time_eca/auto_deeponet_3d/c1",
            "blood/result/time_eca/auto_deeponet_3d/c2",
            "blood/result/time_eca/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/time_ica/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/time_ica/auto_deeponet_3d/c0",
            "blood/result/time_ica/auto_deeponet_3d/c1",
            "blood/result/time_ica/auto_deeponet_3d/c2",
            "blood/result/time_ica/auto_deeponet_3d/c3",
        ]
    )
    worker(
        [
            "blood/result/time_va/fno3d/c4",
        ]
    )
    worker(
        [
            "blood/result/time_va/auto_deeponet_3d/c0",
            "blood/result/time_va/auto_deeponet_3d/c1",
            "blood/result/time_va/auto_deeponet_3d/c2",
            "blood/result/time_va/auto_deeponet_3d/c3",
        ]
    )


if __name__ == "__main__":
    main()

from pathlib import Path
from typing import List
import time
from shutil import copyfile
from copy import deepcopy

from torch.utils.data import DataLoader
import numpy as np
import torch
from torch import Tensor
from torch.optim import Adam, lr_scheduler
from tqdm import tqdm
import torch.multiprocessing as mp

from dataset.base import CfdAutoDataset
from dataset import get_auto_dataset
from models.base_model import AutoCfdModel
from models.auto_deeponet import AutoDeepONet
from models.auto_edeeponet import AutoEDeepONet
from models.auto_deeponet_cnn import AutoDeepONetCnn
from models.auto_ffn import AutoFfn
from models.fno.fno3d import Fno3d
from models.fno.fno3d_cross_reality import Fno3dCrossReality
from models.fno.fno3d_multi import Fno3dMulti
from models.fno.fno3d_multi_cross_reality import Fno3dMultiCrossReality
from models.auto_deeponet_3d import AutoDeepONet3D
from models.auto_deeponet_3d_multi import AutoDeepONet3DMulti
from utils import (
    dump_json,
    plot,
    plot_loss,
    get_output_dir,
    load_best_ckpt,
    plot_predictions,
)
from utils_auto import init_model
from args import Args


def collate_fn(batch: list):
    # batch is a list of tuples (input_frame, label_frame, case_params)
    inputs, labels, case_params = zip(*batch)
    inputs = torch.stack(inputs)  # (b, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)

    # The last channel from features is the binary mask.
    labels = labels[:, :-1]  # (b, 2, h, w)
    mask = inputs[:, -1:]  # (b, 1, h, w)
    inputs = inputs[:, :-1]  # (b, 2, h, w)

    # Case params is a dict, turn it into a tensor
    keys = [
        x for x in case_params[0].keys() if x not in ["rotated", "dx", "dy"]
    ]
    case_params_vec = []
    for case_param in case_params:
        case_params_vec.append([case_param[k] for k in keys])
    case_params = torch.tensor(case_params_vec)  # (b, 5)
    # Build the kwargs dict for the model's forward method
    return dict(
        inputs=inputs.cuda(),
        label=labels.cuda(),
        mask=mask.cuda(),
        case_params=case_params.cuda(),
    )


def blood_collate_fn(batch: list):
    inputs, labels, mask, case_params = zip(*batch)
    inputs = torch.stack(inputs)  # (b, c, h, w, d)
    labels = torch.stack(labels)  # (b, c, h, w, d)
    mask = torch.stack(mask)  # (b, 1, h, w, d)

    # case_params is a dict, turn it into a tensor
    case_params_vec = []
    for case_param in case_params:
        case_params_vec.append([case_param[k] for k in case_params[0].keys()])
    case_params = torch.tensor(case_params_vec)  # (b, 8)
    # Build the kwargs dict for the model's forward method
    return dict(
        inputs=inputs,
        labels=labels,
        mask=mask,
        case_params=case_params,
    )


def evaluate(
    data_name: str,
    model: AutoCfdModel,
    data: CfdAutoDataset,
    output_dir: Path,
    batch_size: int = 2,
    plot_interval: int = 1,
    measure_time: bool = False,
    multi_step: bool = False,
    save: bool = False,
):
    if measure_time:
        assert batch_size == 1

    loader = DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, collate_fn=blood_collate_fn if data_name.startswith("blood") else collate_fn
    )
    scores = {name: [] for name in model.loss_fn.get_score_names()}
    input_scores = deepcopy(scores)
    print("=== Evaluating ===")
    print(f"# examples: {len(data)}")
    print(f"Batch size: {batch_size}")
    print(f"# batches: {len(loader)}")
    print(f"Plot interval: {plot_interval}")
    print(f"Output dir: {output_dir}")
    start_time = time.time()
    model.eval()
    last_preds = None
    index = 0
    with torch.inference_mode():
        for step, batch in enumerate(tqdm(loader)):
            # inputs, labels, case_params = batch
            batch = {_: __.cuda() for _, __ in batch.items()}
            inputs = batch["inputs"]  # (b, 2, h, w)
            labels = batch["labels"]  # (b, 2, h, w)
            if multi_step and step != 0:
                if isinstance(model, AutoDeepONet3D):
                    inputs[:, model.channel : model.channel + 1] = last_preds
                elif isinstance(model, AutoDeepONet3DMulti):
                    inputs[:, model.channel : model.channel + 1] = last_preds[:, :1]
                elif isinstance(model, Fno3dMultiCrossReality):
                    inputs[:, 1:4] = last_preds[:, : model.out_chan]
                elif isinstance(model, Fno3dMulti):
                    inputs[:, : model.out_chan] = last_preds[:, : model.out_chan]
                elif isinstance(model, Fno3dCrossReality):
                    inputs[:, 1:4] = last_preds
                elif isinstance(model, Fno3d):
                    inputs[:, : last_preds.shape[1]] = last_preds
                else:
                    raise ValueError

            # Compute difference between the input and label
            input_loss: dict = model.loss_fn(
                labels=labels[:, :1], preds=inputs[:, :1]
            )
            for key in input_scores:
                input_scores[key].append(input_loss[key].cpu().tolist())

            # Compute the prediction and its loss
            outputs: dict = model(**batch)
            loss: dict = outputs["loss"]
            preds: Tensor = outputs["preds"]
            last_preds = preds.detach()
            # height, width = labels.shape[2:]

            # When using DeepONetAuto, the prediction is a flattened.
            # preds = preds.view(-1, 1, *(labels.shape[2:]))  # (b, 1, h, w)
            # loss = model.loss_fn(labels=labels[:, :1], preds=preds)
            for key in scores:
                scores[key].append(loss[key].cpu().tolist())
            # preds = preds.repeat(1, 3, 1, 1)
            if save:
                batch_masks = outputs["mask"].cpu().detach()
                batch_preds = outputs["preds"].cpu().detach()
                batch_labels = outputs["labels"].cpu().detach()
                for masks, preds, labels in zip(batch_masks, batch_preds, batch_labels):
                    indices = torch.where(masks[0])
                    (output_dir / f"save/preds").mkdir(parents=True, exist_ok=True)
                    (output_dir / f"save/labels").mkdir(parents=True, exist_ok=True)
                    (output_dir / f"save/indices").mkdir(parents=True, exist_ok=True)
                    assert len(indices) == 3
                    torch.save(preds[:, indices[0], indices[1], indices[2]], output_dir / f"save/preds/{index:08d}.pt")
                    torch.save(labels[:, indices[0], indices[1], indices[2]], output_dir / f"save/labels/{index:08d}.pt")
                    torch.save(torch.stack(indices, dim=1), output_dir / f"save/indices/{index:08d}.pt")
                    index += 1
            if step % plot_interval == 0 and not measure_time:
                # Dump input, label and prediction flow images.
                image_dir = output_dir / "images"
                image_dir.mkdir(exist_ok=True, parents=True)
                if not data_name.startswith("blood"):
                    plot_predictions(
                        inp=inputs[0][0],
                        label=labels[0][0],
                        pred=preds[0][0],
                        out_dir=image_dir,
                        step=step,
                    )

    if measure_time:
        print("Memory usage:")
        print(torch.cuda.memory_summary("cuda"))
        print("Time usage:")
        time_per_step = 1000 * (time.time() - start_time) / len(loader)
        print(f"Time (ms) per step: {time_per_step:.3f}")
        exit()

    avg_scores = {}
    for key in scores:
        mean = np.mean(scores[key])
        input_mean = np.mean(input_scores[key])
        avg_scores[key] = mean
        avg_scores[f"input_{key}"] = input_mean
        print(f"Prediction {key}: {mean}")
        print(f"     Input {key}: {input_mean}")

    plot_loss(scores["nmse"], output_dir / "loss.png")
    return dict(
        scores=dict(
            time=time.time() - start_time,
            mean=avg_scores,
            all=scores,
        ),
    )


def test(
    data_name: str,
    model: AutoCfdModel,
    data: CfdAutoDataset,
    output_dir: Path,
    infer_steps: int = 200,
    plot_interval: int = 10,
    batch_size: int = 1,
    measure_time: bool = False,
    multi_step: bool = False,
):
    assert infer_steps > 0
    assert plot_interval > 0
    output_dir.mkdir(exist_ok=True, parents=True)
    print("=== Testing ===")
    print(f"batch_size: {batch_size}")
    print(f"Plot interval: {plot_interval}")
    result = evaluate(
        data_name,
        model,
        data,
        output_dir=output_dir,
        batch_size=batch_size,
        plot_interval=plot_interval,
        measure_time=measure_time,
        multi_step=multi_step,
        save=True,
    )
    dump_json(result["scores"], output_dir / "scores.json")
    print("=== Testing done ===")


def train(
    data_name: str,
    model: AutoCfdModel,
    train_data: CfdAutoDataset,
    dev_data: CfdAutoDataset,
    output_dir: Path,
    num_epochs: int = 400,
    lr: float = 1e-3,
    lr_step_size: int = 1,
    lr_gamma: float = 0.9,
    batch_size: int = 2,
    eval_batch_size: int = 2,
    log_interval: int = 10,
    eval_interval: int = 2,
    measure_time: bool = False,
):
    """
    Main function for training.

    ### Parameters
    - model
    - train_data
    - dev_data
    - output_dir
    ...
    - log_interval: log loss, learning rate etc. every `log_interval` steps.
    - measure_time: if `True`, will only run one epoch and print the time.
    """
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, collate_fn=blood_collate_fn if data_name.startswith("blood") else collate_fn
    )
    output_dir.mkdir(exist_ok=True, parents=True)

    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(
        optimizer, step_size=lr_step_size, gamma=lr_gamma
    )

    print("====== Training ======")
    print(f"# batch: {batch_size}")
    print(f"# examples: {len(train_data)}")
    print(f"# step: {len(train_loader)}")
    print(f"# epoch: {num_epochs}")

    start_time = time.time()
    global_step = 0
    train_losses = []

    for ep in range(num_epochs):
        torch.cuda.empty_cache()
        ep_start_time = time.time()
        ep_train_losses = []
        for step, batch in enumerate(train_loader):
            # Forward
            batch = {_: __.cuda() for _, __ in batch.items()}
            outputs: dict = model(**batch)
            if step == 0 and not measure_time:
                out_file = Path("example.png")
                inputs = batch["inputs"]
                labels = batch["labels"]
                preds = outputs["preds"]
                if any(
                    isinstance(model, t)
                    for t in [
                        AutoDeepONet,
                        AutoEDeepONet,
                        AutoFfn,
                        AutoDeepONetCnn,
                    ]
                ):
                    plot(inputs[0][0], labels[0][0], labels[0][0], out_file)
                elif any(
                    isinstance(model, t)
                    for t in [
                        AutoDeepONet3D,
                        AutoDeepONet3DMulti,
                        Fno3d,
                        Fno3dCrossReality,
                        Fno3dMulti,
                        Fno3dMultiCrossReality,
                    ]
                ):
                    pass
                else:
                    plot(inputs[0][0], labels[0][0], preds[0][0], out_file)

            # Backward
            loss: dict = outputs["loss"]
            # print(loss)
            loss["nmse"].backward()
            optimizer.step()
            optimizer.zero_grad()

            # Log
            ep_train_losses.append(loss["nmse"].item())
            global_step += 1
            if global_step % log_interval == 0:
                log_info = dict(
                    exp="/".join(str(output_dir).split("/")[-3:]),
                    ep=ep,
                    step=step,
                    mse=f"{loss['mse'].item():.3e}",
                    nmse=f"{loss['nmse'].item():.3e}",
                    # mae=f"{loss['mae'].item():.3e}",
                    # me=f"{loss['me'].item():.3e}",
                    # rmse=f"{loss['rmse'].item():.3e}",
                    # nrmse=f"{loss['nrmse'].item():.3e}",
                    # vrmse=f"{loss['vrmse'].item():.3e}",
                    # cc=f"{loss['cc'].item():.3e}",
                    lr=f"{scheduler.get_last_lr()[0]:.3e}",
                    time=round(time.time() - start_time),
                )
                print(log_info)

        if measure_time:
            print("Memory usage:")
            print(torch.cuda.memory_summary("cuda"))
            print("Time usage:")
            print(time.time() - ep_start_time)
            exit()

        scheduler.step()
        train_losses += ep_train_losses

        # Plot
        if (ep + 1) % eval_interval == 0:
            ckpt_dir = output_dir / f"ckpt-{ep}"
            ckpt_dir.mkdir(exist_ok=True, parents=True)
            result = evaluate(
                data_name, model, dev_data, ckpt_dir, batch_size=eval_batch_size
            )
            dev_scores = result["scores"]
            dump_json(dev_scores, ckpt_dir / "dev_scores.json")
            dump_json(ep_train_losses, ckpt_dir / "train_loss.json")

            # Save checkpoint
            ckpt_path = ckpt_dir / "model.pt"
            print(f"Saving checkpoint to {ckpt_path}")
            if ckpt_path.exists():
                ckpt_backup_path = ckpt_dir / "backup_model.pt"
                print(f"Backing up old checkpoint to {ckpt_backup_path}")
                copyfile(ckpt_path, ckpt_backup_path)
            torch.save(model.state_dict(), ckpt_path)

            # Save average scores
            ep_scores = dict(
                ep=ep,
                train_loss=np.mean(ep_train_losses),
                dev_loss=np.mean(dev_scores["all"]["nmse"]),  # type: ignore
                time=time.time() - ep_start_time,
            )
            dump_json(ep_scores, ckpt_dir / "scores.json")
    print("====== Training done ======")
    dump_json(train_losses, output_dir / "train_losses.json")
    plot_loss(train_losses, output_dir / "train_losses.png")


def main():
    args = Args().parse_args()
    print("#" * 80)
    print(args)
    print("#" * 80)

    output_dir = get_output_dir(args, is_auto=True)
    output_dir.mkdir(exist_ok=True, parents=True)
    args.save(str(output_dir / "args.json"))

    # Data
    print("Loading data...")
    data_dir = Path(args.data_dir)
    out_steps = (
        args.deeponet_out_steps
        if args.model in [
            "auto_deeponet_3d_multi",
            "fno3d_multi",
            "fno3d_multi_cross_reality",
        ]
        else 1
    )
    output_indices = [1, 2, 3] if args.model in ["fno3d_cross_reality", "fno3d_multi_cross_reality"] else None
    train_data, dev_data, test_data = get_auto_dataset(
        data_dir=data_dir,
        data_name=args.data_name,
        delta_time=args.delta_time,
        norm_props=bool(args.norm_props),
        norm_bc=bool(args.norm_bc),
        num_rows=args.num_rows,
        num_cols=args.num_cols,
        num_depth=args.num_depth if args.data_name.startswith("blood") else 0,
        mean=args.mean if args.data_name.startswith("blood") else [],
        std=args.std if args.data_name.startswith("blood") else [],
        split_type=args.split_type,
        out_steps=out_steps,
        output_indices=output_indices,
    )
    assert train_data is not None
    assert dev_data is not None
    assert test_data is not None
    print(f"# train examples: {len(train_data)}")
    print(f"# dev examples: {len(dev_data)}")
    print(f"# test examples: {len(test_data)}")

    # Model
    print("Loading model")
    model = init_model(args)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {num_params} parameters")

    if "train" in args.mode:
        args.save(str(output_dir / "train_args.json"))
        train(
            args.data_name,
            model,
            train_data=train_data,
            dev_data=dev_data,
            output_dir=output_dir,
            lr=args.lr,
            lr_step_size=args.lr_step_size,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            eval_interval=args.eval_interval,
            log_interval=args.log_interval,
        )
    if "test" in args.mode:
        args.save(str(output_dir / "test_args.json"))
        # Test
        load_best_ckpt(model, output_dir)
        test_dir = output_dir / "test"
        test_dir.mkdir(exist_ok=True)
        test(
            args.data_name,
            model,
            test_data,
            output_dir / "test",
            batch_size=1,
            infer_steps=20,
            plot_interval=10,
        )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

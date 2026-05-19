import os
import time
import torch
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from datetime import datetime
from collections import Counter
from scipy.stats import pearsonr, ConstantInputWarning

from metrics import RMSE, NRMSE, VRMSE, ME
from dataset import zero_score_denormalize
from utils import save_checkpoint_dual

def epoch_forward(dataloader, model, criterion, optimizer, device, writer, epoch, scheduler=None):
    if scheduler is None:
        tag = "Train"
        model.train()
        step = epoch * len(dataloader)
    else:
        tag = "Val"
        model.eval()
        step = None

    epoch_loss = 0.
    epoch_data_loss = 0.
    epoch_physical_loss = 0.
    for viscosity, coord, t, tar_t, cur_pressure, cur_velocity, next_pressure, next_velocity in tqdm(dataloader, desc=tag, leave=False):
        if tag == "Train":
            optimizer.zero_grad()
        
        cur_dynamic = torch.cat([cur_pressure,  cur_velocity],  dim=-1)
        next_dynamic = torch.cat([next_pressure, next_velocity], dim=-1)

        t = t.to(device)
        tar_t = tar_t.to(device)
        coord = coord.to(device)
        viscosity = viscosity.to(device)
        x, y, z = coord[:, :, 0:1], coord[:, :, 1:2], coord[:, :, 2:3]
        cur_dynamic = cur_dynamic.to(device)
        next_dynamic = next_dynamic.to(device)

        if criterion.lambda_physics != 0:
            x, y, z, t = x.requires_grad_(True), y.requires_grad_(True), z.requires_grad_(True), t.requires_grad_(True)
            
        outputs = model(cur_dynamic, torch.cat([x, y, z, t], dim=-1), tar_t)

        losses = criterion.stpe_loss(viscosity=viscosity, x=x, y=y, z=z, t=t,
                                   p_truth=next_dynamic[:, :, 0:1], u_truth=next_dynamic[:, :, 1:2], v_truth=next_dynamic[:, :, 2:3], w_truth=next_dynamic[:, :, 3:4],
                                   p_pred=outputs[:, :, 0:1], u_pred=outputs[:, :, 1:2], v_pred=outputs[:, :, 2:3], w_pred=outputs[:, :, 3:4],
                                   writer=writer, step=step)
        
        if criterion.lambda_physics != 0:
            loss, data_loss, physical_loss = losses
            epoch_physical_loss += physical_loss.item()
        else:
            loss, data_loss = losses
        epoch_loss += loss.item()
        epoch_data_loss += data_loss.item()
        loss.backward()

        if tag == "Train":
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            step += 1
        else:
            model.zero_grad(set_to_none=True)
        
    epoch_loss /= len(dataloader)
    epoch_data_loss /= len(dataloader)
    epoch_physical_loss /= len(dataloader)
    if tag == "Val":
        scheduler.step(epoch_loss)
    
    if criterion.lambda_physics != 0:
        return epoch_loss, epoch_data_loss, epoch_physical_loss
    else:
        return epoch_loss, epoch_data_loss

# def test(dataloader, model, device, model_path, output_dir, epoch, is_training, is_IDloss=False):
#     pressure_norm = dataloader.dataset.pressure_norm
#     velocity_norm = dataloader.dataset.velocity_norm
#     dynamic_mean = np.concatenate((pressure_norm["mean"], velocity_norm["mean"]))
#     dynamic_std = np.concatenate((pressure_norm["std"], velocity_norm["std"]))

#     if is_IDloss is False:
#         if is_training is False and model_path is not None:
#             model.load_state_dict(torch.load(model_path, weights_only=True))
#             model.eval()
            
#     with torch.no_grad():
#         # ====== 修改：指标通道数 4 -> 5 ======
#         metric_rmse  = RMSE(5)
#         metric_nrmse = NRMSE(5)
#         metric_vrmse = VRMSE(5)
#         metric_me    = ME(5)

#         truth = []
#         predict = []

#         # ====== 新增：每次循环的相关系数记录容器（5 个通道）======
#         corr_per_iter = [[] for _ in range(5)]  # [ [corr_P...], [corr_u...], ..., [corr_V...] ]

#         for viscosity, coord, t, cur_pressure, cur_velocity, next_pressure, next_velocity in dataloader:
#             cur_dynamic = torch.cat([cur_pressure,  cur_velocity],  dim=-1)
#             next_dynamic = torch.cat([next_pressure, next_velocity], dim=-1)

#             if is_IDloss is False:
#                 t = t.to(device)
#                 coord = coord.to(device)
#                 x, y, z = coord[:, :, 0:1], coord[:, :, 1:2], coord[:, :, 2:3]

#                 cur_dynamic = cur_dynamic.to(device)
#                 outputs = model(cur_dynamic, torch.cat([x, y, z, t], dim=-1))
#                 outputs_cpu = outputs.detach().cpu().reshape(-1, outputs.size(-1)).numpy()
#                 outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)
#             else:
#                 outputs_cpu = cur_dynamic.detach().reshape(-1, cur_dynamic.size(-1)).numpy()
#                 outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)

#             next_dynamic = next_dynamic.detach().reshape(-1, next_dynamic.size(-1)).numpy()

#             # ====== 新增：为 truth / pred 追加速度模长列 V ======
#             # 约定列顺序保持为 [P, u, v, w, V]
#             def _append_speed_mag(arr4):
#                 # arr4: shape (N, 4) -> [P, u, v, w]
#                 mag = np.linalg.norm(arr4[:, 1:4], axis=1, keepdims=True)  # (N,1)
#                 return np.concatenate([arr4, mag], axis=1)  # (N,5)

#             next_dynamic_5 = _append_speed_mag(next_dynamic)
#             outputs_cpu_5  = _append_speed_mag(outputs_cpu)

#             truth.append(next_dynamic_5)
#             predict.append(outputs_cpu_5)

#             # ====== 修改：指标输入为包含 V 的 5 列数据 ======
#             metric_rmse.compute(next_dynamic_5, outputs_cpu_5)
#             metric_nrmse.compute(next_dynamic_5, outputs_cpu_5)
#             metric_vrmse.compute(next_dynamic_5, outputs_cpu_5)
#             metric_me.compute(next_dynamic_5, outputs_cpu_5)

#             # ====== 新增：每个循环计算一次 5 通道相关系数并记录（不画图、不写文件）======
#             for i in range(5):
#                 x_col = next_dynamic_5[:, i]
#                 y_col = outputs_cpu_5[:, i]
#                 mask = np.isfinite(x_col) & np.isfinite(y_col)
#                 if np.any(mask):
#                     with warnings.catch_warnings():
#                         warnings.filterwarnings("ignore", category=ConstantInputWarning)
#                         try:
#                             corr, _ = pearsonr(x_col[mask], y_col[mask])
#                         except Exception:
#                             corr = float("nan")
#                 else:
#                     corr = float("nan")
#                 corr_per_iter[i].append(corr)

#         truth_combined = np.concatenate(truth, axis=0)
#         predict_combined = np.concatenate(predict, axis=0)

#         # ====== 修改：保存 CSV 时包含 V 列（仅在非训练阶段）======
#         if is_training is not True:
#             cols = ["P", "u", "v", "w", "V"]
#             df_truth = pd.DataFrame(truth_combined, columns=cols)
#             df_pred  = pd.DataFrame(predict_combined, columns=cols)
#             df_truth.to_csv(os.path.join(output_dir, f"truth_epoch.csv"), index=False)
#             df_pred.to_csv(os.path.join(output_dir, f"pred_epoch.csv"), index=False)

#         metric_file = open(os.path.join(output_dir,"metrics.txt"), "a")
#         metric_file.write("-" * 128 + "\n")
#         if is_training is not True:
#             metric_file.write(f"Best epoch\t{epoch}\n")
#         else:
#             metric_file.write(f"Epoch\t{epoch}\n")
#         metric_rmse.display(metric_file)
#         metric_nrmse.display(metric_file)
#         metric_vrmse.display(metric_file)
#         metric_me.display(metric_file)

#         # ====== 新增：把每循环相关系数统计为 mean±std 写入文件 ======
#         labels = ["P", "u", "v", "w", "V"]
#         metric_file.write("Correlation:")
#         for i, name in enumerate(labels):
#             vals = np.array(corr_per_iter[i], dtype=float)
#             mean = np.nanmean(vals) if vals.size > 0 else float("nan")
#             std  = np.nanstd(vals)  if vals.size > 0 else float("nan")
#             metric_file.write(f"\t{mean:.4e}±{std:.4e}")

#         # ====== 修改：绘图从 4 列 -> 5 列，并新增 V 面板 ======
#         # 注意：保留计算与绘图，但不再把相关系数写入文件
#         fig, axs = plt.subplots(1, 5, figsize=(38, 5))

#         for i in range(5):
#             x_col = truth_combined[:, i]
#             y_col = predict_combined[:, i]

#             mask = np.isfinite(x_col) & np.isfinite(y_col)
#             if not np.any(mask):
#                 continue

#             x = x_col[mask]
#             y = y_col[mask]

#             # P 用 0.1，其余(含 V)用 1e-3
#             step = 0.1 if i == 0 else 1e-3

#             qx = np.round(x / step).astype(np.int64)
#             qy = np.round(y / step).astype(np.int64)

#             keys = list(zip(qx, qy))
#             freq = Counter(keys)
#             freqs = np.array([freq[k] for k in keys], dtype=np.int64)

#             sc = axs[i].scatter(x, y, c=freqs, cmap='viridis', s=5, alpha=0.75)
#             plt.colorbar(sc, ax=axs[i], label='Frequency')

#             axs[i].set_title(labels[i])
#             axs[i].set_xlabel('Truth')
#             axs[i].set_ylabel('Predict')
#             axs[i].set_aspect('equal')

#             min_value = np.minimum(x.min(), y.min())
#             max_value = np.maximum(x.max(), y.max())
#             grid = np.linspace(min_value, max_value, 128)
#             axs[i].plot(grid, grid, color='red', label='y = x')

#             # with warnings.catch_warnings():
#             #     warnings.filterwarnings("ignore", category=ConstantInputWarning)
#             #     try:
#             #         corr, _ = pearsonr(x, y)
#             #     except Exception:
#             #         corr = float("nan")
#             # 不再写入 metric_file

#         plt.tight_layout()
#         plt.savefig(os.path.join(output_dir,f"auto{epoch}.png"))
#         plt.close(fig)

#         metric_file.close()

def test(dataloader, model, device, model_path, output_dir, epoch, is_training, is_IDloss=False):
    start_epoch_time = time.time()
    
    pressure_norm = dataloader.dataset.pressure_norm
    velocity_norm = dataloader.dataset.velocity_norm
    dynamic_mean = np.concatenate((pressure_norm["mean"], velocity_norm["mean"]))
    dynamic_std = np.concatenate((pressure_norm["std"], velocity_norm["std"]))

    # === 假定每个 case 有固定 20 个 step，且 dataloader 为 case-step 顺序 ===
    steps_per_case = 20  # 如果将来有变化，这里改一下即可

    if is_IDloss is False:
        if is_training is False and model_path is not None:
            model.load_state_dict(torch.load(model_path, weights_only=True))
            model.eval()
            
    with torch.no_grad():
        # ====== 原总指标：保留（对所有 step 汇总） ======
        metric_rmse  = RMSE(5)
        metric_nrmse = NRMSE(5)
        metric_vrmse = VRMSE(5)
        metric_me    = ME(5)

        # ====== 新增：每个 step 的指标对象（使用原有类方法） ======
        step_rmse  = [RMSE(5)  for _ in range(steps_per_case)]
        step_nrmse = [NRMSE(5) for _ in range(steps_per_case)]
        step_vrmse = [VRMSE(5) for _ in range(steps_per_case)]
        step_me    = [ME(5)    for _ in range(steps_per_case)]

        truth = []
        predict = []

        # ====== 相关系数：整体按 iteration 统计（保留） ======
        corr_per_iter = [[] for _ in range(5)]  # [ [corr_P...], [corr_u...], ..., [corr_V...] ]

        # ====== 新增：按 step 累积每次 iteration 的相关系数，用于后面 mean±std ======
        # 结构：step_corr[step_idx][channel] = [corr1, corr2, ...]
        step_corr = [
            [[] for _ in range(5)]  # 5 通道
            for _ in range(steps_per_case)
        ]

        for iter_idx, (viscosity, coord, t, tar_t, cur_pressure, cur_velocity, next_pressure, next_velocity) in enumerate(dataloader):
            cur_dynamic = torch.cat([cur_pressure,  cur_velocity],  dim=-1)
            next_dynamic = torch.cat([next_pressure, next_velocity], dim=-1)

            if is_IDloss is False:
                t = t.to(device)
                tar_t = tar_t.to(device)
                coord = coord.to(device)
                x, y, z = coord[:, :, 0:1], coord[:, :, 1:2], coord[:, :, 2:3]

                cur_dynamic = cur_dynamic.to(device)
                outputs = model(cur_dynamic, torch.cat([x, y, z, t], dim=-1), tar_t)
                outputs_cpu = outputs.detach().cpu().reshape(-1, outputs.size(-1)).numpy()
                outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)
            else:
                outputs_cpu = cur_dynamic.detach().reshape(-1, cur_dynamic.size(-1)).numpy()
                outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)

            next_dynamic = next_dynamic.detach().reshape(-1, next_dynamic.size(-1)).numpy()

            # ====== 为 truth / pred 追加速度模长列 V，列顺序 [P, u, v, w, V] ======
            def _append_speed_mag(arr4):
                # arr4: shape (N, 4) -> [P, u, v, w]
                mag = np.linalg.norm(arr4[:, 1:4], axis=1, keepdims=True)  # (N,1)
                return np.concatenate([arr4, mag], axis=1)  # (N,5)

            next_dynamic_5 = _append_speed_mag(next_dynamic)
            outputs_cpu_5  = _append_speed_mag(outputs_cpu)

            truth.append(next_dynamic_5)
            predict.append(outputs_cpu_5)

            # ====== 总体指标（所有 step 一起算） ======
            metric_rmse.compute(next_dynamic_5, outputs_cpu_5)
            metric_nrmse.compute(next_dynamic_5, outputs_cpu_5)
            metric_vrmse.compute(next_dynamic_5, outputs_cpu_5)
            metric_me.compute(next_dynamic_5, outputs_cpu_5)

            # ====== 按 step 累积指标 ======
            step_idx = iter_idx % steps_per_case
            step_rmse[step_idx].compute(next_dynamic_5, outputs_cpu_5)
            step_nrmse[step_idx].compute(next_dynamic_5, outputs_cpu_5)
            step_vrmse[step_idx].compute(next_dynamic_5, outputs_cpu_5)
            step_me[step_idx].compute(next_dynamic_5, outputs_cpu_5)

            # ====== 相关系数：一次循环算一次 5 通道 corr ======
            for i in range(5):
                x_col = next_dynamic_5[:, i]
                y_col = outputs_cpu_5[:, i]
                mask = np.isfinite(x_col) & np.isfinite(y_col)
                if np.any(mask):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=ConstantInputWarning)
                        try:
                            corr, _ = pearsonr(x_col[mask], y_col[mask])
                        except Exception:
                            corr = float("nan")
                else:
                    corr = float("nan")

                # 整体按 iteration 的统计
                corr_per_iter[i].append(corr)
                # 按 step 的统计：把这一 iter 的 corr 记到对应 step 里
                step_corr[step_idx][i].append(corr)

        print(f"Epoch Time: {time.time() - start_epoch_time:.2f} sec")
        
        truth_combined = np.concatenate(truth, axis=0)
        predict_combined = np.concatenate(predict, axis=0)

        # ====== 保存 CSV（包含 V 列，仅在非训练阶段）======
        if is_training is not True:
            cols = ["P", "u", "v", "w", "V"]
            df_truth = pd.DataFrame(truth_combined, columns=cols)
            df_pred  = pd.DataFrame(predict_combined, columns=cols)
            df_truth.to_csv(os.path.join(output_dir, f"truth_epoch.csv"), index=False)
            df_pred.to_csv(os.path.join(output_dir, f"pred_epoch.csv"), index=False)

        metric_file = open(os.path.join(output_dir,"metrics.txt"), "a")
        metric_file.write("-" * 128 + "\n")
        if is_training is not True:
            metric_file.write(f"Best epoch\t{epoch}\n")
        else:
            metric_file.write(f"Epoch\t{epoch}\n")

        # ====== 1. 写入「所有 step 合起来」的总体指标（原逻辑） ======
        metric_file.write("== Overall metrics (all steps) ==\n")
        metric_rmse.display(metric_file)
        metric_nrmse.display(metric_file)
        metric_vrmse.display(metric_file)
        metric_me.display(metric_file)

        # ====== 2. 写入「按 step」的各项指标 ======
        metric_file.write("\n== Per-step metrics ==\n")
        for s in range(steps_per_case):
            metric_file.write(f"\n[Step {s}]\n")
            step_rmse[s].display(metric_file)
            step_nrmse[s].display(metric_file)
            step_vrmse[s].display(metric_file)
            step_me[s].display(metric_file)

        labels = ["P", "u", "v", "w", "V"]

        # ====== 3. 整体相关系数 mean±std（按 iteration） ======
        metric_file.write("\nCorrelation over iterations (mean±std):")
        for i, name in enumerate(labels):
            vals = np.array(corr_per_iter[i], dtype=float)
            mean = np.nanmean(vals) if vals.size > 0 else float("nan")
            std  = np.nanstd(vals)  if vals.size > 0 else float("nan")
            metric_file.write(f"\t{name}: {mean:.4e}±{std:.4e}")
        metric_file.write("\n")

        # ====== 4. 新增：按 step 的相关系数 mean±std ======
        metric_file.write("\n== Per-step correlation over iterations (mean±std) ==\n")
        # 表头
        metric_file.write("Step")
        for name in labels:
            metric_file.write(f"\t{name}_mean\t{name}_std")
        metric_file.write("\n")

        for s in range(steps_per_case):
            metric_file.write(f"{s}")
            for ch in range(5):
                vals = np.array(step_corr[s][ch], dtype=float)
                if vals.size > 0:
                    mean = np.nanmean(vals)
                    std  = np.nanstd(vals)
                    metric_file.write(f"\t{mean:.4e}\t{std:.4e}")
                else:
                    metric_file.write("\t nan\t nan")
            metric_file.write("\n")

        metric_file.close()

def train_val(epoches, output_dir, train_dataloader, val_dataloader, test_dataloader, model, criterion, optimizer, device, writer, scheduler, start_epoch, test_epoch_slot):
    best_val_loss = float('inf')
    best_epoch = 0
    last_save = None
    best_epoch_name = None
    for epoch in range(start_epoch, start_epoch + epoches):
        print("-" * 128)
        print("Epoch", epoch)
        start_epoch_time = time.time()
        if criterion.lambda_physics != 0:
            train_loss, data_loss, physical_loss = epoch_forward(dataloader=train_dataloader, model=model, criterion=criterion, optimizer=optimizer, device=device, writer=writer, epoch=epoch)
            val_loss, _, _ = epoch_forward(dataloader=val_dataloader, model=model, criterion=criterion, optimizer=optimizer, device=device, writer=writer, epoch=epoch, scheduler=scheduler)
            writer.add_scalars('Epoch loss', {'data': data_loss,'physical': physical_loss}, epoch)
        else:
            train_loss, data_loss = epoch_forward(dataloader=train_dataloader, model=model, criterion=criterion, optimizer=optimizer, device=device, writer=writer, epoch=epoch)
            val_loss, _ = epoch_forward(dataloader=val_dataloader, model=model, criterion=criterion, optimizer=optimizer, device=device, writer=writer, epoch=epoch, scheduler=scheduler)
        writer.add_scalars('Training loss', {'train': train_loss,'val': val_loss}, epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            # 使用时间戳+epoch 作为前缀，保存两份，并删除上一次的两份
            prefix = datetime.now().strftime(r"%Y-%m-%d-%H-%M-%S") + f"-{epoch}"
            train_ckpt_path, model_weights_path = save_checkpoint_dual(
                output_dir=output_dir,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_epoch_name=None,
                best_metric=best_val_loss,
                opt=None,
                last_save=last_save,   # 若不为 None，会删除上一份（两份文件）
                prefix=prefix
            )
            last_save = (train_ckpt_path, model_weights_path)

            # 兼容原 test() 的用法：仅权重文件名传给 best_epoch_name
            best_epoch_name = os.path.basename(model_weights_path)
        
        if epoch != 0 and (epoch + 1) % test_epoch_slot == 0 and epoch != start_epoch + epoches - 1:
            test(dataloader=test_dataloader, model=model, device=device, model_path=None, output_dir=output_dir, epoch=epoch, is_training=True)
    
        print(f"Epoch Time: {time.time() - start_epoch_time:.2f} sec")
    return best_epoch, best_epoch_name

def multi_step_test(dataloader, model, device, model_path, output_dir, epoch, selected, x_seq, is_training, is_IDloss=False):
    pressure_norm = dataloader.dataset.pressure_norm
    velocity_norm = dataloader.dataset.velocity_norm
    dynamic_mean = np.concatenate((pressure_norm["mean"], velocity_norm["mean"]))
    dynamic_std  = np.concatenate((pressure_norm["std"],  velocity_norm["std"]))

    if is_IDloss is False:
        if (is_training is False) and (model_path is not None):
            model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
            model.eval()

    num_steps = len(x_seq)  # 例如 20

    with torch.no_grad():
        truth = []
        predict = []

        # ========== 按 step 建立“累进”指标容器 ==========
        rmse_steps   = [RMSE(4)  for _ in range(num_steps)]
        nrmse_steps  = [NRMSE(4) for _ in range(num_steps)]
        vrmse_steps  = [VRMSE(4) for _ in range(num_steps)]
        me_steps     = [ME(4)    for _ in range(num_steps)]

        outputs_inputs = None  # 防止未定义引用

        for i, (viscosity, coord, t, cur_pressure, cur_velocity, next_pressure, next_velocity) in enumerate(dataloader):
            # 基于 dataloader 的顺序（case-major），定位当前 step 索引
            step_idx = i % num_steps

            # 每个 case 的第一个 step，必须用数据集给的当前态作为输入；
            # 非第一个 step 则把上一步的预测作为下一步输入（自回归）
            is_first_of_case = (step_idx == 0)
            if is_first_of_case or outputs_inputs is None:
                cur_dynamic = torch.cat([cur_pressure, cur_velocity], dim=-1)
            else:
                cur_dynamic = outputs_inputs

            next_dynamic = torch.cat([next_pressure, next_velocity], dim=-1)

            if is_IDloss is False:
                t = t.to(device)
                coord = coord.to(device)
                x, y, z = coord[:, :, 0:1], coord[:, :, 1:2], coord[:, :, 2:3]

                cur_dynamic = cur_dynamic.to(device)
                outputs = model(cur_dynamic, torch.cat([x, y, z, t], dim=-1))
                outputs_inputs = outputs.detach().cpu()
                outputs_cpu = outputs_inputs.reshape(-1, outputs.size(-1)).numpy()
                outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)
            else:
                outputs_inputs = cur_dynamic  # 直接把当前态当“预测”
                outputs_cpu = outputs_inputs.detach().reshape(-1, cur_dynamic.size(-1)).numpy()
                outputs_cpu = zero_score_denormalize(data=outputs_cpu, mean=dynamic_mean, std=dynamic_std)

            next_dynamic_np = next_dynamic.detach().reshape(-1, next_dynamic.size(-1)).numpy()

            # 保存 truth / pred（保持你原来的写法）
            truth.append(next_dynamic_np)
            predict.append(outputs_cpu)

            # ====== 关键改动：把本 batch 记到“对应 step 的累进指标”里 ======
            rmse_steps[step_idx].compute(next_dynamic_np, outputs_cpu)
            nrmse_steps[step_idx].compute(next_dynamic_np, outputs_cpu)
            vrmse_steps[step_idx].compute(next_dynamic_np, outputs_cpu)
            me_steps[step_idx].compute(next_dynamic_np, outputs_cpu)

        # ====== 聚合出长度为 num_steps(=20) 的逐步指标 ======
        rmse_hist  = np.stack([m.get_value() for m in rmse_steps],  axis=0)  # (T,4)
        nrmse_hist = np.stack([m.get_value() for m in nrmse_steps], axis=0)  # (T,4)
        vrmse_hist = np.stack([m.get_value() for m in vrmse_steps], axis=0)  # (T,4)
        me_hist    = np.stack([m.get_value() for m in me_steps],    axis=0)  # (T,4)

        truth_combined   = np.concatenate(truth,   axis=0)
        predict_combined = np.concatenate(predict, axis=0)

        # ====== 保存输出（保持你原来的导出逻辑）======
        if is_training is not True:
            os.makedirs(output_dir, exist_ok=True)
            cols = ["P", "u", "v", "w"]

            # truth / pred
            pd.DataFrame(truth_combined,   columns=cols).to_csv(os.path.join(output_dir, "truth_epoch.csv"), index=False)
            pd.DataFrame(predict_combined, columns=cols).to_csv(os.path.join(output_dir, "pred_epoch.csv"),  index=False)

            # per-step metrics（长度为 num_steps）
            df_rmse  = pd.DataFrame(rmse_hist,  columns=cols)
            df_nrmse = pd.DataFrame(nrmse_hist, columns=cols)
            df_me    = pd.DataFrame(me_hist,    columns=cols)
            df_vrmse = pd.DataFrame(vrmse_hist, columns=cols)

            # 需要 CSV 就放开下面四行
            # df_rmse.to_csv(os.path.join(output_dir, "rmse_epoch.csv"),  index=False)
            # df_nrmse.to_csv(os.path.join(output_dir, "nrmse_epoch.csv"), index=False)
            # df_me.to_csv(os.path.join(output_dir, "me_epoch.csv"),       index=False)
            # df_vrmse.to_csv(os.path.join(output_dir, "vrmse_epoch.csv"), index=False)

            # 画图（横向 1x4）
            fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=150, sharey=False)
            panels = [
                (df_rmse,  "Per-step RMSE",  "RMSE"),
                (df_nrmse, "Per-step NRMSE", "NRMSE"),
                (df_vrmse, "Per-step VRMSE", "VRMSE"),
                (df_me,    "Per-step ME",    "Mean Error"),
            ]
            for ax, (df, title, y_label) in zip(axes, panels):
                for c in df.columns[selected]:
                    ax.plot(x_seq, df[c], label=c, linewidth=2)
                ax.set_title(title)
                ax.set_xlabel("Step Index")
                ax.set_ylabel(y_label)
                ax.grid(True)

            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)
            plt.tight_layout(rect=(0, 0, 1, 0.90))
            plt.savefig(os.path.join(output_dir, "metrics_epoch.png"))
            plt.close()



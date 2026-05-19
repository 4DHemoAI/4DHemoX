# checkpoint.py
import os
import json
import torch
import numpy as np

def _safe_remove(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass

def save_checkpoint_dual(
    output_dir: str,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,  # e.g. ReduceLROnPlateau
    best_epoch_name: str | None = None,
    best_metric: float | None = None,
    opt=None,
    last_save: tuple[str, str] | None = None,  # (train_ckpt_path, model_weights_path)
    prefix: str = "epoch",
):
    """
    保存两份：
    1) 训练用：完整 checkpoint（含 model/optimizer/scheduler/RNG 等）
    2) 测试用：仅模型权重（兼容你原来的 test 加载方式）

    如果 last_save 不为 None，则会先删除上一次保存的这两份文件。
    返回 (train_ckpt_path, model_weights_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 删除上一次两份保存
    if last_save is not None:
        prev_train_ckpt, prev_model_weights = last_save
        _safe_remove(prev_train_ckpt)
        _safe_remove(prev_model_weights)

    # 构造文件名
    train_ckpt_name = f"ckpt-{prefix}-{epoch:04d}.pt"     # 训练用
    model_weights_name = f"model-{prefix}-{epoch:04d}.pth"  # 测试用（仅 state_dict）

    train_ckpt_path = os.path.join(output_dir, train_ckpt_name)
    model_weights_path = os.path.join(output_dir, model_weights_name)

    # 训练用（完整）
    ckpt = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
        "best_epoch_name": best_epoch_name,
        "best_metric": best_metric,
        "torch_rng_state": torch.get_rng_state(),
        "np_rng_state": np.random.get_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "opt": vars(opt) if opt is not None else None,
    }
    torch.save(ckpt, train_ckpt_path)

    # 测试用（仅权重，兼容你原 test 的 torch.load(..., weights_only=True) 逻辑）
    torch.save(model.state_dict(), model_weights_path)

    # 可选：保存一个简单的 meta，便于人看（不影响功能）
    # meta = {
    #     "epoch": epoch,
    #     "train_ckpt": os.path.basename(train_ckpt_path),
    #     "model_weights": os.path.basename(model_weights_path),
    #     "best_epoch_name": best_epoch_name,
    #     "best_metric": best_metric,
    # }
    # with open(os.path.join(output_dir, f"meta-{prefix}-{epoch:04d}.json"), "w", encoding="utf-8") as f:
    #     json.dump(meta, f, ensure_ascii=False, indent=2)

    return train_ckpt_path, model_weights_path


def load_checkpoint_for_train(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,  # e.g. ReduceLROnPlateau
) -> int:
    """
    仅加载训练用 checkpoint（完整），返回 start_epoch（下次要开始的 epoch）
    """
    ckpt = torch.load(ckpt_path)

    # 恢复模型/优化器/调度器
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("scheduler_state_dict") is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    # 恢复 RNG（若存在）
    if "torch_rng_state" in ckpt and ckpt["torch_rng_state"] is not None:
        torch.set_rng_state(ckpt["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in ckpt and ckpt["cuda_rng_state_all"] is not None:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])
    if "np_rng_state" in ckpt and ckpt["np_rng_state"] is not None:
        np.random.set_state(ckpt["np_rng_state"])

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    return start_epoch

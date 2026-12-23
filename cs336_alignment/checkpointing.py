"""断点续训 (checkpoint / resume) 工具。

一个可恢复的 checkpoint 目录结构::

    <output_dir>/<prefix><step>/
        COMPLETE                 # 最后写入的完成标记; 只有带该文件的目录才是完整 checkpoint
        training_state.json      # 业务状态 (step / global_step / swanlab run id ...)
        model/                   # HuggingFace save_pretrained
        tokenizer/               # HuggingFace tokenizer
        optimizer.pt             # optimizer state_dict (CPU tensors)
        rng_state.pt             # python / numpy / torch / cuda 随机数状态

保存时先写临时目录, 所有文件写完后最后写 COMPLETE 标记, 再整体 rename 成正式目录.
因此训练进程在保存途中被杀掉时, 只会残留一个缺少 COMPLETE 的临时目录,
自动查找最新 checkpoint 时会跳过它, 不会出现"目录存在但加载不了"的情况。
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


COMPLETE_MARKER = "COMPLETE"
STATE_FILE = "training_state.json"
MODEL_DIR = "model"
TOKENIZER_DIR = "tokenizer"
OPTIMIZER_FILE = "optimizer.pt"
RNG_FILE = "rng_state.pt"


def seed_everything(seed: int) -> None:
    """固定 python / numpy / torch 的随机种子, 保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def install_sigterm_handler() -> None:
    """把 SIGTERM 转成 KeyboardInterrupt, 让训练循环能捕获并保存 checkpoint。

    Modal 任务超时或被抢占时发送 SIGTERM; 默认行为是直接退出, 不会走 Python 的
    KeyboardInterrupt 分支。安装该处理器后, 中断时也会执行保存逻辑。
    """

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt(f"收到 SIGTERM (signal={signum})")

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        # 非主线程等场景无法设置信号处理器, 忽略即可
        pass


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[dict[str, Any]]) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        # 恢复时的 GPU 数量可能与保存时不同, 逐个尽力恢复
        device_count = torch.cuda.device_count()
        state_list = list(cuda_state)
        if len(state_list) == device_count:
            torch.cuda.set_rng_state_all(state_list)
        else:
            for device_index, rng_state in enumerate(state_list[:device_count]):
                torch.cuda.set_rng_state(rng_state, device_index)


def to_cpu(obj: Any) -> Any:
    """递归地把 state_dict 里的 tensor 搬到 CPU, 避免把优化器显存状态写盘时额外占用显存。"""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj


def _checkpoint_step(path: Path, prefix: str) -> Optional[int]:
    name = path.name
    if not name.startswith(prefix):
        return None
    suffix = name[len(prefix):].lstrip("-_")
    if not suffix.isdigit():
        return None
    return int(suffix)


def is_complete_checkpoint(path: str | Path, prefix: str = "checkpoint") -> bool:
    path = Path(path)
    return path.is_dir() and _checkpoint_step(path, prefix) is not None and (path / COMPLETE_MARKER).exists()


def list_checkpoints(output_dir: str | Path, prefix: str = "checkpoint") -> list[tuple[int, Path]]:
    """返回 [(step, path), ...], 按 step 升序, 只包含完整 checkpoint。"""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if not path.is_dir():
            continue
        step = _checkpoint_step(path, prefix)
        if step is None or not (path / COMPLETE_MARKER).exists():
            continue
        checkpoints.append((step, path))
    return sorted(checkpoints, key=lambda item: item[0])


def find_latest_checkpoint(output_dir: str | Path, prefix: str = "checkpoint") -> Optional[Path]:
    checkpoints = list_checkpoints(output_dir, prefix)
    return checkpoints[-1][1] if checkpoints else None


def resolve_resume_checkpoint(
    output_dir: str | Path,
    resume: Optional[str],
    prefix: str = "checkpoint",
) -> Optional[Path]:
    """解析 --resume 参数。

    - None / "none": 不续训
    - "auto"        : 在 output_dir 下自动找 step 最大的完整 checkpoint;
                      一个都没有时打印警告并返回 None (从头开始, 方便放进重试脚本)
    - 其它字符串     : 作为具体 checkpoint 目录使用, 必须是完整 checkpoint
    """
    if resume is None or str(resume).lower() in {"", "none", "false", "no"}:
        return None

    if str(resume).lower() == "auto":
        latest = find_latest_checkpoint(output_dir, prefix)
        if latest is None:
            print(f"[Checkpoint] ⚠️ 在 {output_dir} 下未找到完整的 {prefix}<step> checkpoint, 将从头开始训练。")
        return latest

    path = Path(resume)
    if not path.is_dir():
        raise FileNotFoundError(f"--resume: checkpoint 目录不存在: {path}")
    if not (path / COMPLETE_MARKER).exists():
        raise FileNotFoundError(
            f"--resume: {path} 不是完整的 checkpoint (缺少 {COMPLETE_MARKER} 标记)。"
            "如果它是旧版本只保存了模型权重的目录, 请从 --model_id 重新开始训练。"
        )
    return path


def save_checkpoint(
    output_dir: str | Path,
    step: int,
    policy: PreTrainedModel,
    optimizer: Optional[torch.optim.Optimizer],
    tokenizer: Optional[PreTrainedTokenizerBase],
    state: dict[str, Any],
    prefix: str = "checkpoint",
    keep_last_n: int = 0,
) -> Path:
    """原子地保存一个可续训 checkpoint, 返回最终目录。

    state 里至少应包含恢复训练所需的业务字段 (如 next_step / global_step),
    会自动补充 swanlab run id 和 args 快照由调用方决定是否传入。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_dir = output_dir / f"{prefix}{step}"
    tmp_dir = output_dir / f".{prefix}{step}.tmp-{uuid.uuid4().hex}"
    tmp_dir.mkdir()

    try:
        policy.save_pretrained(tmp_dir / MODEL_DIR)
        if tokenizer is not None:
            tokenizer.save_pretrained(tmp_dir / TOKENIZER_DIR)
        if optimizer is not None:
            torch.save(to_cpu(optimizer.state_dict()), tmp_dir / OPTIMIZER_FILE)
        torch.save(capture_rng_state(), tmp_dir / RNG_FILE)
        with open(tmp_dir / STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)

        # 完成标记最后写: 进程如果在上面任意一步被杀, 这个目录不会被当成可恢复 checkpoint
        (tmp_dir / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")

        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(tmp_dir, final_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    if keep_last_n and keep_last_n > 0:
        prune_checkpoints(output_dir, keep_last_n, prefix)

    return final_dir


def prune_checkpoints(output_dir: str | Path, keep_last_n: int, prefix: str = "checkpoint") -> None:
    checkpoints = list_checkpoints(output_dir, prefix)
    for _, path in checkpoints[: max(0, len(checkpoints) - keep_last_n)]:
        shutil.rmtree(path, ignore_errors=True)


def load_training_state(checkpoint_dir: str | Path) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    state_path = checkpoint_dir / STATE_FILE
    if not state_path.exists():
        return {}
    with open(state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_optimizer_state_dict(
    checkpoint_dir: str | Path, device: str | torch.device = "cpu"
) -> Optional[dict[str, Any]]:
    path = Path(checkpoint_dir) / OPTIMIZER_FILE
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


def load_rng_state(checkpoint_dir: str | Path) -> Optional[dict[str, Any]]:
    path = Path(checkpoint_dir) / RNG_FILE
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def get_model_dir(checkpoint_dir: str | Path) -> Path:
    """返回 checkpoint 里的 HF 模型目录; 兼容旧版直接把权重复制在 checkpoint 根目录的情况。"""
    checkpoint_dir = Path(checkpoint_dir)
    model_dir = checkpoint_dir / MODEL_DIR
    return model_dir if model_dir.is_dir() else checkpoint_dir


def get_tokenizer_dir(checkpoint_dir: str | Path) -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    for candidate in (checkpoint_dir / TOKENIZER_DIR, checkpoint_dir / MODEL_DIR, checkpoint_dir):
        if (candidate / "tokenizer_config.json").exists() or (candidate / "tokenizer.json").exists():
            return candidate
    return get_model_dir(checkpoint_dir)

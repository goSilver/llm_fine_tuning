"""
公共配置与工具函数 — 所有实验的共享基础设施。

职责：
- 统一随机种子（seed=42）
- 配置 dataclass（全局实验控制政策）
- 显存/计时采集
- 结果 JSON 序列化
"""

import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# ============================================================
# 全局控制政策（所有实验共享）
# ============================================================

SEED = 42
MAX_SEQ_LENGTH = 512  # 关键词任务实际输入仅 200-400 字，统一截断
MAX_NEW_TOKENS = 128  # 推理评估统一限制

# 训练骨架（所有实验复用，除非被消融扫描覆盖）
DEFAULT_TRAINING_ARGS = {
    "max_steps": 1000,
    "per_device_train_batch_size": 4,
    "learning_rate": 5e-5,
    "bf16": True,
    "warmup_steps": 50,
    "logging_steps": 10,
    "save_steps": 100,
    "eval_steps": 100,
    "save_total_limit": 2,
    "eval_strategy": "steps",
    "load_best_model_at_end": True,
}

# 默认 LoRA 配置
DEFAULT_LORA_CONFIG = {
    "r": 4,
    "lora_alpha": 8,
    "lora_dropout": 0.05,
    "bias": "none",
    "target_modules": "all-linear",
    "task_type": "CAUSAL_LM",
}


# ============================================================
# 实验配置 dataclass
# ============================================================

@dataclass
class ExperimentConfig:
    """单个实验的完整配置"""
    exp_id: str
    phase: int
    description: str
    model_name: str
    method: str  # "full_sft" | "lora" | "qlora" | "unsloth"
    dataset: str = "keywords"
    max_seq_length: int = MAX_SEQ_LENGTH
    max_new_tokens: int = MAX_NEW_TOKENS
    training_args: dict = field(default_factory=lambda: dict(DEFAULT_TRAINING_ARGS))
    lora_config: dict | None = None
    quant_config: dict | None = None
    unsloth_config: dict | None = None
    # 受控变量标记
    controlled_variables: list[str] = field(default_factory=list)
    changed_variable: str = ""
    # 输出路径
    output_dir: str = ""


@dataclass
class ExperimentResult:
    """单个实验的运行结果"""
    exp_id: str
    seed: int = SEED
    # 训练指标
    final_eval_loss: float | None = None
    train_runtime_seconds: float | None = None
    seconds_per_step: float | None = None
    peak_gpu_memory_mb: float | None = None
    # 评估指标
    em: float | None = None          # Exact Match
    token_f1: float | None = None     # Token-level F1
    precision: float | None = None
    recall: float | None = None
    format_compliance: float | None = None  # 格式合规率
    # loss 曲线数据
    log_history: list[dict] = field(default_factory=list)
    # 原始数据
    raw_outputs: list[dict] = field(default_factory=list)


# ============================================================
# 种子设置
# ============================================================

def set_seed(seed: int = SEED):
    """固定 Python、NumPy、PyTorch 的随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 显存与计时工具
# ============================================================

def get_gpu_memory_mb() -> float:
    """获取当前 GPU 峰值显存（MB）"""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024 / 1024


def reset_gpu_memory_stats():
    """重置显存统计（在训练开始前调用）"""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class Timer:
    """上下文管理器，记录耗时"""
    def __init__(self):
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start_time


# ============================================================
# 结果持久化
# ============================================================

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_result(result: ExperimentResult, phase: int):
    """将实验结果保存到 results/phase{N}/ 目录"""
    phase_dir = RESULTS_DIR / f"phase{phase}"
    phase_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "exp_id": result.exp_id,
        "seed": result.seed,
        "final_eval_loss": result.final_eval_loss,
        "train_runtime_seconds": result.train_runtime_seconds,
        "seconds_per_step": result.seconds_per_step,
        "peak_gpu_memory_mb": result.peak_gpu_memory_mb,
        "em": result.em,
        "token_f1": result.token_f1,
        "precision": result.precision,
        "recall": result.recall,
        "format_compliance": result.format_compliance,
        "log_history": result.log_history,
        "raw_outputs": result.raw_outputs,
    }

    filepath = phase_dir / f"{result.exp_id}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return filepath


def load_result(exp_id: str, phase: int) -> dict:
    """加载已保存的实验结果"""
    filepath = RESULTS_DIR / f"phase{phase}" / f"{exp_id}.json"
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_results() -> dict[str, dict]:
    """加载全部实验结果。支持两种格式：
    1. dict + exp_id：sweep_lora.py 保存的训练指标
    2. list + prediction/reference：eval_harness.py 的评估结果（自动计算 EM/F1）
    返回 {exp_id: result_dict}
    """
    from .metrics import evaluate_all

    all_results = {}
    if not RESULTS_DIR.exists():
        return all_results

    for phase_dir in sorted(RESULTS_DIR.iterdir()):
        if not phase_dir.is_dir():
            continue
        for result_file in phase_dir.glob("*.json"):
            exp_id = result_file.stem  # 文件名即 exp_id
            with open(result_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict) and "exp_id" in data:
                all_results[data["exp_id"]] = data
            elif isinstance(data, list) and len(data) > 0 and "prediction" in data[0]:
                # raw eval 列表 → 计算指标
                predictions = [r["prediction"] for r in data]
                references = [r["reference"] for r in data]
                metrics = evaluate_all(predictions, references)
                existing = all_results.get(exp_id, {})
                existing.update({
                    "exp_id": exp_id,
                    "em": metrics["em"],
                    "token_f1": metrics["token_f1"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "format_compliance": metrics["format_compliance"],
                })
                all_results[exp_id] = existing

    return all_results

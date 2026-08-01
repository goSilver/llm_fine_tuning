"""
配置驱动的 LoRA 超参数扫描器。

支持的扫描维度：
- rank: {4, 8, 16, 32} 配合 alpha=2r
- learning_rate: {1e-5, 5e-5, 1e-4, 2e-4}
- batch_size: {4, 8, 16} (通过 gradient_accumulation_steps)
- dropout: {0, 0.05, 0.1}
- 量化类型: {nf4, fp4, 8bit, no_double_quant}
- 过拟合研究: max_steps {500, 1000, 2000, 4000}

用法（在 GPU 环境执行）：
    python scripts/sweep_lora.py --mode rank
    python scripts/sweep_lora.py --mode lr
    python scripts/sweep_lora.py --mode all
"""

import argparse
import json
import os
import sys
from pathlib import Path

# === AutoDL 国内环境：使用 HF 镜像 ===
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")

# 将项目根目录加入 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer

from scripts.common import (
    MAX_SEQ_LENGTH,
    SEED,
    ExperimentResult,
    get_gpu_memory_mb,
    reset_gpu_memory_stats,
    save_result,
    set_seed,
)


# ============================================================
# 扫描模式定义
# ============================================================

SWEEP_CONFIGS = {
    "rank": {
        "description": "LoRA rank 消融 (r ∈ {4, 8, 16, 32}, alpha=2r)",
        "base_model": "Qwen/Qwen3-8B",
        "method": "lora",
        "params": {
            "r": [4, 8, 16, 32],
            "lora_alpha": [8, 16, 32, 64],  # alpha = 2r
            "lora_dropout": [0.05, 0.05, 0.05, 0.05],
        },
    },
    "lr": {
        "description": "学习率扫描 (lr ∈ {1e-5, 5e-5, 1e-4, 2e-4})",
        "base_model": "Qwen/Qwen3-8B",
        "method": "lora",
        "params": {
            "learning_rate": [1e-5, 5e-5, 1e-4, 2e-4],
            "r": [4, 4, 4, 4],
            "lora_alpha": [8, 8, 8, 8],
        },
    },
    "batch": {
        "description": "有效 batch size 扫描 (batch ∈ {4, 8, 16})",
        "base_model": "Qwen/Qwen3-8B",
        "method": "lora",
        "params": {
            "gradient_accumulation_steps": [1, 2, 4],
            "r": [4, 4, 4],
            "lora_alpha": [8, 8, 8],
        },
    },
    "quant": {
        "description": "量化类型消融 (nf4 vs fp4 vs 8bit vs no_double_quant)",
        "base_model": "Qwen/Qwen3-8B",
        "method": "qlora",
        "params": {
            "quant_type": ["nf4", "fp4", "int8", "nf4_no_double"],
        },
    },
    "dropout": {
        "description": "Dropout 消融 (dropout ∈ {0, 0.05, 0.1})",
        "base_model": "Qwen/Qwen3-8B",
        "method": "lora",
        "params": {
            "lora_dropout": [0.0, 0.05, 0.1],
            "r": [8, 8, 8],
            "lora_alpha": [16, 16, 16],
        },
    },
    "overfit": {
        "description": "过拟合研究 (max_steps ∈ {500, 1000, 2000, 4000}, 5k 样本)",
        "base_model": "Qwen/Qwen3-8B",
        "method": "lora",
        "params": {
            "max_steps": [500, 1000, 2000, 4000],
        },
    },
}


# ============================================================
# 数据管线
# ============================================================

def load_keywords_dataset(train_path: str = None, test_path: str = None):
    """加载 keywords 数据集并转为标准消息格式"""
    project_root = Path(__file__).resolve().parent.parent

    if train_path is None:
        train_path = str(project_root / "data" / "keywords_data_train.jsonl")
    if test_path is None:
        test_path = str(project_root / "data" / "keywords_data_test.jsonl")

    # 使用 datasets 库加载 JSONL 文件
    import json as _json

    # 先用 json 读取，再用 Dataset.from_list
    train_data = []
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            train_data.append(_json.loads(line.strip()))

    test_data = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            test_data.append(_json.loads(line.strip()))

    # 转为 messages 格式
    def to_messages(sample):
        conversation = sample["conversation"]
        messages = []
        for item in conversation:
            messages.append({"role": "user", "content": item["human"]})
            messages.append({"role": "assistant", "content": item["assistant"]})
        return {"messages": messages}

    from datasets import Dataset

    train_dataset = Dataset.from_list([to_messages(s) for s in train_data])
    test_dataset = Dataset.from_list([to_messages(s) for s in test_data])

    return {"train": train_dataset, "test": test_dataset}


# ============================================================
# 模型加载（按方法）
# ============================================================

def load_model_for_method(model_name: str, method: str, quant_config: dict | None = None):
    """根据方法（lora/qlora/unsloth）加载模型"""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if method == "qlora" and quant_config:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit="int8" not in str(quant_config),
            load_in_8bit="int8" in str(quant_config),
            bnb_4bit_quant_type=quant_config.get("quant_type", "nf4"),
            bnb_4bit_use_double_quant=quant_config.get("double_quant", True),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config if not quant_config.get("is_8bit") else None,
            load_in_8bit=quant_config.get("is_8bit", False),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

    return model, tokenizer


# ============================================================
# 单次训练运行
# ============================================================

def run_single_experiment(
    exp_id: str,
    model_name: str,
    method: str,
    training_args: dict,
    lora_config: dict | None = None,
    quant_config: dict | None = None,
    phase: int = 4,
    train_dataset=None,
    eval_dataset=None,
) -> ExperimentResult:
    """执行单次训练并返回 ExperimentResult"""
    set_seed(SEED)
    reset_gpu_memory_stats()

    print(f"\n{'='*60}")
    print(f"  实验: {exp_id}")
    print(f"  方法: {method} | 模型: {model_name}")
    print(f"  LoRA: {lora_config}")
    print(f"  训练参数: {training_args}")
    print(f"{'='*60}\n")

    # 加载模型
    model, tokenizer = load_model_for_method(model_name, method, quant_config)

    # LoRA 配置
    peft_config = None
    if lora_config:
        peft_config = LoraConfig(
            r=lora_config["r"],
            lora_alpha=lora_config.get("lora_alpha", lora_config["r"] * 2),
            lora_dropout=lora_config.get("lora_dropout", 0.05),
            bias=lora_config.get("bias", "none"),
            target_modules=lora_config.get("target_modules", "all-linear"),
            task_type="CAUSAL_LM",
        )

    # 训练参数
    output_dir = f"/root/autodl-tmp/sft/sweep/{exp_id}"
    sft_config = SFTConfig(
        output_dir=output_dir,
        max_steps=training_args.get("max_steps", 1000),
        per_device_train_batch_size=training_args.get(
            "per_device_train_batch_size", 4
        ),
        gradient_accumulation_steps=training_args.get(
            "gradient_accumulation_steps", 1
        ),
        learning_rate=training_args.get("learning_rate", 5e-5),
        logging_steps=training_args.get("logging_steps", 10),
        logging_dir=training_args.get("logging_dir", "/root/tf-logs"),
        save_steps=training_args.get("save_steps", 100),
        save_total_limit=training_args.get("save_total_limit", 1),
        eval_strategy=training_args.get("eval_strategy", "steps"),
        eval_steps=training_args.get("eval_steps", 100),
        load_best_model_at_end=training_args.get("load_best_model_at_end", True),
        bf16=training_args.get("bf16", True),
        warmup_steps=training_args.get("warmup_steps", 50),
        seed=SEED,
        report_to=training_args.get("report_to", "none"),
    )

    # 初始化 Trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # 训练
    import time
    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - start_time

    # 收集结果
    result = ExperimentResult(
        exp_id=exp_id,
        seed=SEED,
        final_eval_loss=float(train_result.training_loss) if train_result else None,
        train_runtime_seconds=elapsed,
        seconds_per_step=elapsed / training_args.get("max_steps", 1000)
        if training_args.get("max_steps", 0) > 0
        else None,
        peak_gpu_memory_mb=get_gpu_memory_mb(),
        log_history=trainer.state.log_history if hasattr(trainer.state, "log_history") else [],
    )

    # 保存 LoRA adapter
    if peft_config:
        trainer.save_model(output_dir + "/best")

    # 保存结果
    save_result(result, phase)
    print(f"\n  完成: {exp_id} | loss={result.final_eval_loss:.4f} | "
          f"时间={elapsed:.1f}s | 显存={result.peak_gpu_memory_mb:.0f}MB")

    return result


# ============================================================
# 扫描入口
# ============================================================

def run_sweep(mode: str):
    """按指定模式运行完整扫描"""
    if mode not in SWEEP_CONFIGS:
        available = ", ".join(SWEEP_CONFIGS.keys())
        print(f"未知扫描模式: {mode}，可用: {available}")
        return

    config = SWEEP_CONFIGS[mode]
    print(f"\n扫描模式: {mode} — {config['description']}")

    # 加载数据
    dataset_dict = load_keywords_dataset()
    train_dataset = dataset_dict["train"]
    eval_dataset = dataset_dict["test"]

    # 轴向参数
    param_axes = config["params"]
    keys = list(param_axes.keys())
    n_runs = len(list(param_axes.values())[0])

    results = []
    for i in range(n_runs):
        # 构建本次运行的参数
        run_params = {}
        for key in keys:
            run_params[key] = param_axes[key][i]

        exp_id = f"sweep_{mode}_run{i+1}"

        # 区分量化类型实验的特殊配置
        quant_cfg = None
        method = config["method"]
        if mode == "quant":
            quant_type = param_axes["quant_type"][i]
            quant_cfg = {
                "quant_type": "nf4" if "nf4" in quant_type else "fp4",
                "double_quant": "no_double" not in quant_type,
                "is_8bit": quant_type == "int8",
            }
            if quant_cfg["is_8bit"]:
                method = "qlora_8bit"

        # LoRA 配置
        lora_cfg = {
            "r": run_params.get("r", 4),
            "lora_alpha": run_params.get("lora_alpha", 8),
            "lora_dropout": run_params.get("lora_dropout", 0.05),
        }

        # 训练参数
        training = {
            "max_steps": run_params.get("max_steps", 1000),
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": run_params.get(
                "gradient_accumulation_steps", 1
            ),
            "learning_rate": run_params.get("learning_rate", 5e-5),
        }

        # 过拟合实验用子采样数据
        cur_train = train_dataset
        if mode == "overfit":
            # 用前 5000 条
            cur_train = train_dataset.select(range(min(5000, len(train_dataset))))

        result = run_single_experiment(
            exp_id=exp_id,
            model_name=config["base_model"],
            method=method,
            training_args=training,
            lora_config=lora_cfg,
            quant_config=quant_cfg,
            phase=4,
            train_dataset=cur_train,
            eval_dataset=eval_dataset,
        )
        results.append(result)

    print(f"\n扫描完成: {mode} — 共 {len(results)} 次运行")


def main():
    parser = argparse.ArgumentParser(description="LoRA 超参数扫描器")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=list(SWEEP_CONFIGS.keys()),
        help=f"扫描模式: {', '.join(SWEEP_CONFIGS.keys())}",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="训练数据目录（默认 data/）",
    )
    args = parser.parse_args()

    run_sweep(args.mode)


if __name__ == "__main__":
    main()

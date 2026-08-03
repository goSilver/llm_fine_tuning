"""
Exp 12：DeepSpeed ZeRO3 × keywords 数据 — 补齐 5 方法同任务横向总表

与 Phase 1-4 的对齐配置：
- 数据：keywords_data_train.jsonl（与其他方法一致）
- 训练骨架：1000 步, lr=5e-5, warmup_ratio=0.1, bf16
- 序列长度：512（统一控制）
- seed：42（统一控制）

用法：
    accelerate launch --config-file default_config.yaml 8b_sft-deepspeed-zeRO3-keywords.py

DeepSpeed ZeRO-3 配置由 accelerate config 或命令行 --deepspeed 指定。
"""

import os
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ============================================================
# 环境配置
# ============================================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf"

# ============================================================
# 全局种子（对齐 Phase 1-4）
# ============================================================
SEED = 42
MAX_SEQ_LENGTH = 512

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================
# 模型加载
# ============================================================
model_name = "Qwen/Qwen3-8B"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.model_max_length = MAX_SEQ_LENGTH

# ============================================================
# 数据加载 — keywords 数据（对齐 Phase 1-4）
# ============================================================
dataset_dict = load_dataset("json", data_files="data/keywords_data_train.jsonl")
dataset_dict = dataset_dict["train"].train_test_split(test_size=0.1, seed=SEED)


def map_func(example):
    """将原始对话格式转为 OpenAI Chat 消息格式"""
    conversation = example["conversation"]
    messages = []
    for item in conversation:
        messages.append({"role": "user", "content": item["human"]})
        messages.append({"role": "assistant", "content": item["assistant"]})
    return {"messages": messages}


dataset_dict = dataset_dict.map(
    map_func,
    batched=False,
    remove_columns=["conversation_id", "category",
                     "conversation", "dataset"],
)

print(f"训练集: {len(dataset_dict['train'])} 条")
print(f"验证集: {len(dataset_dict['test'])} 条")

# ============================================================
# 训练参数 — 对齐 Phase 1-4 的 1000 步骨架
# ============================================================
training_args = SFTConfig(
    output_dir="/root/autodl-tmp/sft/Qwen3-8B/sft-deepspeed-keywords",
    max_steps=1000,                       # 与 Phase 1-4 对齐
    per_device_train_batch_size=1,          # 从 8 降到 1
    gradient_accumulation_steps=64,         # 从 8 提到 64，有效 batch 不变
    learning_rate=5e-5,                   # 与 Phase 1-4 对齐
    logging_steps=10,
    logging_dir="/root/tf-logs",
    save_steps=100,
    save_total_limit=1,
    eval_strategy="steps",
    eval_steps=100,
    load_best_model_at_end=True,
    bf16=True,
    warmup_ratio=0.1,                     # 与 Phase 1-4 对齐
    seed=SEED,
    report_to="tensorboard",
)

# ============================================================
# 训练
# ============================================================
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["test"],
    processing_class=tokenizer,
)

trainer.train()

# 保存最优模型
trainer.save_model("/root/autodl-tmp/sft/Qwen3-8B/sft-deepspeed-keywords/best")
tokenizer.save_pretrained("/root/autodl-tmp/sft/Qwen3-8B/sft-deepspeed-keywords/best")

print("\nExp 12 训练完成！")
print("将此结果填入表 A（5 方法横向总表）的 DeepSpeed ZeRO3 行。")

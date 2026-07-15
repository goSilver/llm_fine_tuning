# 设置 HuggingFace 镜像源和缓存目录
import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HOME']='/root/autodl-tmp/hf'

from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
from trl import SFTConfig,SFTTrainer
import torch

# 加载模型和分词器（bfloat16 精度以节省显存）
model_name = 'Qwen/Qwen3-8B'
model = AutoModelForCausalLM.from_pretrained(model_name,dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 加载 JSONL 数据集，并按 9:1 划分训练集和验证集
dataset_dict = load_dataset('json',data_files="data/psychology_data.jsonl")
dataset_dict = dataset_dict['train'].train_test_split(test_size=0.1)

# 将原始对话格式转为标准消息格式（OpenAI Chat 格式）
def map_func(example):
    conversation = example['conversation']
    messages = []
    for item in conversation:
        messages.append({'role':'user','content':item['human']})
        messages.append({'role':'assistant','content':item['assistant']})
    return {'messages':messages}

dataset_dict = dataset_dict.map(map_func,batched=False,remove_columns=['dataset','conversation','category','conversation_id'])

# 配置训练参数
training_args = SFTConfig(
    output_dir="/root/autodl-tmp/sft/Qwen3-8B/sft-full",  # 模型输出目录
    num_train_epochs=1,                    # 训练轮数
    per_device_train_batch_size=8,         # 每 GPU 训练 batch size
    gradient_accumulation_steps=8,         # 梯度累积步数（等效 batch = 8 × 8 × GPU 数）
    learning_rate=5e-5,                    # 学习率
    logging_steps=10,                      # 每 N 步记录一次日志
    logging_dir='/root/tf-logs',           # TensorBoard 日志目录
    save_steps=20,                         # 每 N 步保存一次 checkpoint
    save_total_limit=1,                    # 最多保留 1 个 checkpoint（自动删除旧文件）
    eval_strategy="steps",                 # 按步数触发验证
    eval_steps=20,                         # 每 N 步执行一次验证集评估
    load_best_model_at_end=True,           # 训练结束后加载最优 checkpoint
    bf16=True,                             # 启用 bfloat16 混合精度训练
    warmup_ratio=0.1                       # 前 10% 步数用于学习率预热
)

# 初始化 Trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["test"],
    processing_class=tokenizer
)

# 开始训练
trainer.train()

# 保存最优模型
trainer.save_model('/root/autodl-tmp/sft/Qwen3-8B/sft-full/best')
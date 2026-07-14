## 大模型微调实战
### 一、基于SFT的模型微调和推理
- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-0.6B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 本次训练参考文章：https://huggingface.co/learn/llm-course/chapter11/3

#### 1.1 环境准备
**1. GPU准备**

在 https://autodl.com/market/list 租用一台 RTX 5090 * 1卡
![](imgs/autodl-rtx5090.png)
显卡配置详情:

![](imgs/rtx5090.png)

**2. 配置环境变量**

在ipynb文件开头添加
```python
%env HF_ENDPOINT=https://hf-mirror.com
%env HF_HOME=/root/autodl-tmp/hf
```

**3. 安装依赖包**

```python
pip install transformers, datasets
```
#### 1.2 模型训练
**1. 模型准备**

见1_sft-train.ipynb文件。
本次选择Qwen/Qwen3-0.6B模型作为基础模型，并下载到本地。

**2. 数据集准备**

见data目录下的keywords_data_train.jsonl、keywords_data_test.jsonl文件。

**3. 模型训练**

训练参数说明：
```python
training_args = SFTConfig(
    output_dir="/root/autodl-tmp/sft/Qwen3-0.6B/sft-full",  # 模型 checkpoint 输出目录
    max_steps=1000,                    # 总训练步数
    per_device_train_batch_size=4,     # 每 GPU 的训练 batch size
    learning_rate=5e-5,               # 学习率
    logging_steps=10,                  # 每 N 步记录一次日志
    logging_dir='/root/tf-logs',       # TensorBoard 日志目录
    save_steps=100,                    # 每 N 步保存一次 checkpoint
    save_total_limit=2,               # 最多保留 checkpoint 数量（超出自动删除旧文件）
    eval_strategy="steps",            # 按步数触发评估（非 epoch）
    eval_steps=100,                    # 每 N 步执行一次验证集评估
    load_best_model_at_end=True,      # 训练结束后加载验证集上表现最好的 checkpoint
    bf16=True,                         # 启用 bfloat16 混合精度训练（节省显存）
    warmup_steps=50                    # 学习率预热步数（从 0 线性增长到 learning_rate）
)
```

**4. 训练结果**

训练截图:
![](imgs/sft-train-result.png)

模型训练结果：
![](imgs/qwen3-06b-after-train.png)

#### 1.3 模型推理
见2_sft-infer.ipynb文件。

### 二、基于LoRA的模型微调、合并和推理

- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-8B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 参考文章：https://huggingface.co/learn/llm-course/chapter11/4

#### 2.1 环境准备

**1. 安装peft包**

```shell
pip install peft
```

#### 2.2 模型训练
**1. 配置LoRA训练参数**

```python
from peft import LoraConfig

# TODO: Configure LoRA parameters
# r: rank dimension for LoRA update matrices (smaller = more compression)
rank_dimension = 4
# lora_alpha: scaling factor for LoRA layers (higher = stronger adaptation)
lora_alpha = 8
# lora_dropout: dropout probability for LoRA layers (helps prevent overfitting)
lora_dropout = 0.05

peft_config = LoraConfig(
    r=rank_dimension,           # Rank dimension - typically between 4-32
    lora_alpha=lora_alpha,      # LoRA scaling factor - typically 2x rank
    lora_dropout=lora_dropout,  # Dropout probability for LoRA layers
    bias="none",                # Bias type for LoRA. the corresponding biases will be updated during training.
    target_modules="all-linear",  # Which modules to apply LoRA to
    task_type="CAUSAL_LM",      # Task type for model architecture
)

···

# Initialize trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["test"],
    processing_class=tokenizer,
    peft_config=peft_config     # 添加LoRA配置
)
```

**2. 训练结果**

训练截图:

![](imgs/lora-train-result.png)

模型训练结果文件：

![](imgs/lora-train-files.png)

#### 2.3 模型合并&推理
**1. 核心代码**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

model_name = "Qwen/Qwen3-8B"

# 加载tokenizer和基础模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16
)

# 加载PEFT模型
peft_model = PeftModel.from_pretrained(
    base_model, "/root/autodl-tmp/sft/Qwen3-8B/sft-LoRA/best", dtype=torch.float16
)

# 合并模型
merged_model = peft_model.merge_and_unload()
```

**2. 合并后的模型文件**

![](imgs/lora-merged-model.png)

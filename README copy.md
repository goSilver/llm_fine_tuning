# 大模型SFT&LoRA微调实战

本项目基于**SFT、LoRA、QLoRA、unsloth**和**DeepSpeed**实践了大模型微调、合并和推理。

**1. 当前现状**

未经过微调的模型回答，包含了许多冗余信息。
![](imgs/unsft-result.png)

**2. 微调目标**

期望模型回答直接返回关键词，不要多余信息。
![](imgs/sft-target.png)

## 一、基于SFT的模型微调和推理
- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-0.6B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 本次训练参考文章：https://huggingface.co/learn/llm-course/chapter11/3

### 1.1 环境准备
**1. GPU准备**

在 https://autodl.com/market/list 租用一台 RTX 5090 * 1卡
![](imgs/autodl-rtx5090.png)
显卡配置详情:
```shell
CPU ：25 核心
内存 ：90 GB
GPU ：NVIDIA GeForce RTX 5090, 1
存储：
  系 统 盘/               ：4% 979M/30G
  数 据 盘/root/autodl-tmp：28% 41G/150G
```
![](imgs/rtx5090.png)

**2. 配置环境变量**

在ipynb文件开头添加
```python
%env HF_ENDPOINT=https://hf-mirror.com
%env HF_HOME=/root/autodl-tmp/hf
```

**3. 安装依赖包**

```python
pip install transformers datasets trl
```
### 1.2 模型训练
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

### 1.3 模型推理
见2_sft-infer.ipynb文件。

## 二、基于LoRA的模型微调、合并和推理

- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-8B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 参考文章：https://huggingface.co/learn/llm-course/chapter11/4

### 2.1 环境准备

**1. 安装peft包**

```shell
pip install peft
```

### 2.2 模型训练
**1. 配置LoRA训练参数**

```python
from peft import LoraConfig

# 配置 LoRA 参数
# r: LoRA 更新矩阵的秩维度（越小压缩率越高）
rank_dimension = 4
# lora_alpha: LoRA 层的缩放系数（越大适配强度越高）
lora_alpha = 8
# lora_dropout: LoRA 层的 dropout 概率（防止过拟合）
lora_dropout = 0.05

peft_config = LoraConfig(
    r=rank_dimension,               # 秩维度，通常取值 4-32
    lora_alpha=lora_alpha,          # LoRA 缩放系数，通常设为 rank 的 2 倍
    lora_dropout=lora_dropout,      # LoRA 层的 dropout 概率
    bias="none",                    # 偏置训练策略，"none" 表示不更新 bias
    target_modules="all-linear",    # 应用 LoRA 的目标模块，"all-linear" 表示所有线性层
    task_type="CAUSAL_LM",          # 任务类型：因果语言模型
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

### 2.3 模型合并&推理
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

## 三、基于QLoRA的模型微调、合并和推理

- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-8B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 参考文章：https://huggingface.co/docs/peft/developer_guides/quantization

### 3.1 环境准备

**1. 安装bitsandbytes包**
```shell
pip install bitsandbytes
```

### 3.2 模型训练
**1. 集成QLoRA配置**
```python
# 加载model和Tokenizer
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

# 集成量化配置BitsAndBytesConfig
# 将 load_in_4bit 设为 True，以便在加载模型时将其量化为 4 位
# 将 bnb_4bit_quant_type 设为 "nf4"，以使用一种特殊的 4 位数据类型来处理从正态分布初始化的权重
# 将 bnb_4bit_use_double_quant 设为 True，以使用嵌套量化方案对已量化的权重进行二次量化
# 将 bnb_4bit_compute_dtype 设为 torch.bfloat16，以使用 bfloat16 实现更快的计算
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model_name = 'Qwen/Qwen3-8B'
# 将配置传递给 from_pretrained 方法。
model = AutoModelForCausalLM.from_pretrained(model_name,quantization_config=config)
# 调用 prepare_model_for_kbit_training() 函数，对量化后的模型进行预处理，以便进行训练。
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained(model_name)
```

**2. 训练结果**

训练截图：
![](imgs/QLoRA-train-result.png)

模型训练结果文件：
![](imgs/QLoRA-train-files.png)

### 3.3 模型合并&推理
**1. 模型合并**

见6_sft_QLoRA_inference.ipynb文件。逻辑同LoRA。

**2. 合并后的模型文件**
![](imgs/QLoRA-train-after.png)

## 四、基于unsloth的模型微调

- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-8B
- 数据集选择：data/keywords_data_train.jsonl、data/keywords_data_test.jsonl
- 参考文章：
  - https://huggingface.co/docs/trl/main/en/unsloth_integration
  - https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide

### 4.1 环境准备

**1. 安装unsloth包**
```shell
pip install unsloth
```

### 4.2 模型训练
**1. 核心代码**
```python
# 加载模型和分词器
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch
from unsloth import FastLanguageModel

model_name = 'Qwen/Qwen3-8B'
max_length = 2048  # 支持自动 RoPE 缩放，可设为任意值

# 加载 4bit 量化模型（节省显存）
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_length,       # 最大序列长度
    dtype=None,                      # None=自动检测。Tesla T4/V100 用 float16，Ampere+ 用 bfloat16
    load_in_4bit=True,               # 启用 4bit 量化以减少显存占用
)

# 对模型添加 LoRA 适配器权重
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                            # LoRA 秩维度，越大适配能力越强但参数量越多
    target_modules=[                 # 应用 LoRA 的目标模块（Qwen 的注意力层和 FFN 层）
        "q_proj",                    # 查询投影
        "k_proj",                    # 键投影
        "v_proj",                    # 值投影
        "o_proj",                    # 输出投影
        "gate_proj",                 # 门控投影
        "up_proj",                   # 上投影
        "down_proj",                 # 下投影
    ],
    lora_alpha=16,                   # LoRA 缩放系数，通常与 r 相同
    lora_dropout=0,                  # Dropout=0 时 unsloth 有优化加速
    bias="none",                     # bias="none" 时 unsloth 有优化加速
    use_gradient_checkpointing=True, # 启用梯度检查点，用算力换显存
    random_state=3407,               # 随机种子，保证可复现性
)
```

**2. 训练结果**

训练截图：
![](imgs/unsloth-train-result.png)

模型训练结果文件：
![](imgs/unsloth-train-files.png)

## 五、基于DeepSpeed的分布式训练

- 硬件资源：H800(80G) * 4
- 模型选择：Qwen/Qwen3-8B
- 数据集选择：data/psychology_data.jsonl
- 参考文章：https://huggingface.co/docs/trl/main/en/deepspeed_integration

### 5.1 环境准备 
**1. 安装依赖包**
```shell
pip install trl accelerate deepspeed
```

### 5.2 模型训练
**1. 生成accelerate配置文件**
```shell
accelerate config
```
![](imgs/accelerate-config.png)

生成配置文件内容如下：
![](imgs/accelerate-config-result.png)

**2. 执行训练命令**
```shell
accelerate launch --config-file /root/.cache/huggingface/accelerate/default_config.yaml  sft-full-deepspeed.py
```

### 5.3 训练结果
分别执行 **4GPU** 下ZeRO3、ZeRO2、ZeRO1的训练耗时如下：
![](imgs/zero-with-4gpu.png)

分别执行 **2GPU** 下ZeRO3的训练耗时如下：
![](imgs/zero-with-2gpu.png)

## 六、基于LLaMA Factory的模型微调

### 6.1 环境准备
**1. 安装LLaMA Factory**

```shell
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e .
pip install -r requirements/metrics.txt
```
参考文章：https://llamafactory.readthedocs.io/en/latest/getting_started/installation.html#llama-factory


**2. 启动web ui**
```shell
llamafactory-cli webui
```
参考文章：https://llamafactory.readthedocs.io/en/latest/getting_started/webui.html

**3. 建立SSH连接**
```shell
ssh -CNg -L 7860:127.0.0.1:7860 -p 17084 root@connect.bjb2.seetacloud.com
```
**4. 访问web ui**
本地浏览器访问：http://127.0.0.1:7860
![](imgs/llama-factory-webui.png)

**5. 训练数据集**
![](imgs/llama-train-result.png)

## 七、综合实战
### 7.1 背景说明
某法律公司需要训练一个用于日常智能咨询的垂直领域大模型LawGPT，要求模型需要具备如下能力：
1. 法律实务咨询回复需要专业
2. 法律法条引用需要真实
3. 法律案件援引需要真实
4. 回答风格需要言简意赅，法言法语不罗嗦
5. 需要将自我认知修改成华少科技研发的LawGPT

### 7.2 环境准备
1. 硬件资源：vGPU-32GB(32GB) * 3
2. 模型选择：Qwen/Qwen3-4B-Instruct-2507
```shell
# 安装modelscope
pip install modelscope[framework]
# 安装torch
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
# 下载模型
modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir ./autodl-tmp/models/Qwen/Qwen3-4B-Instruct-2507
```

### 7.3 数据准备
1. 数据集
   1. 中国现行法律法规数据集：/inaction/data/Chinese-Laws
   2. 专业法律咨询问答数据集：/inaction/data/chinese_law_ft_dataset
   3. 文档型数据集：/inaction/data/clause_list.json
   4. 自我认知数据集：/inaction/data/identity_modify.json

2. 数据处理
   3. 数据抽取&准备：extract_raw_data.ipynb
   4. 统一封装成alpaca格式：data_manipulation.ipynb

### 7.4 模型训练
1. **训练配置&指令**

训练配置：
见qwen3_4b.yaml
```shell
### 核心参数说明
### method
stage: sft                    # 训练阶段：sft（监督微调）
do_train: true                # 是否执行训练
finetuning_type: lora         # 微调方式：lora（低秩适配）
lora_rank: 8                  # LoRA 秩维度，控制适配器参数量
lora_target: all              # LoRA 目标模块，"all" 表示所有线性层

### train
per_device_train_batch_size: 8         # 每 GPU 训练 batch size（根据显存大小调整）
gradient_accumulation_steps: 8          # 梯度累积步数（等效 batch = 8 × 8 × GPU 数）
learning_rate: 1.0e-4                   # 学习率
num_train_epochs: 10.0                  # 训练轮数
lr_scheduler_type: cosine               # 学习率调度策略（cosine 余弦退火）
warmup_ratio: 0.1                       # 前 10% 步数用于学习率预热
bf16: true                              # 启用 bfloat16 混合精度训练（节省显存）
ddp_timeout: 180000000                  # DDP 分布式训练超时时间（毫秒）
resume_from_checkpoint: null            # 断点续训的 checkpoint 路径（null 表示从头训练）
```

训练指令：
```shell
CUDA_VISIBLE_DEVICES=0,1,2 FORCE_TORCHRUN=1 NNODES=1 NODE_RANK=0 NPROC_PER_NODE=3 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 SWANLAB_IGNORE_RANKS=1 llamafactory-cli train /root/qwen3_4b.yaml
```

2. **训练开始**
![](imgs/inaction/train-start.png)

3. **GPU使用情况**
![](imgs/inaction/gpu-usage.png)


### 7.5 训练结果
1. **训练完成**

![](imgs/inaction/train-result.png)

2. **训练指标**

![](imgs/inaction/train-metrics.png)

**训练指标摘要：**

1. **学习率 lr**：正常预热 + 余弦衰减调度，配置策略合规。
2. **训练 loss**：前期快速回落，后期缓慢收敛，整体走势平稳，无剧烈反弹。
3. **梯度范数 grad\_norm**：存在持续性震荡，震荡中枢缓慢抬升；无极端尖峰，不属于恶性梯度爆炸，但梯度稳定性一般。
4. **epoch 稳步递增**，训练流程正常运行，训练算力总 FLOPs 稳步累积。

**效果特征**
1. 回答高度简洁（对比DeepSeek等模型的冗长输出）
2. 普遍包含法条或案例引用（如《残疾人保障法》第37条）

**法条记忆局限性分析**
1. 单条法条在10 epoch中仅出现10次，导致“第X条”精准记忆困难
2. 解决方案：增加epoch数提升重复曝光；或在推理阶段Prompt约束隐藏法条编号，仅保留内容正确性

### 7.6 模型合并&推理&导出
合并基座模型和微调模型，验证模型效果:
1. 合并基座模型和微调模型
2. 自我认知微调生效
3. 垂类知识微调生效
![](imgs/inaction/model-merge-and-chat.png)

4. 模型导出
![](imgs/inaction/model-merge-and-export.png)


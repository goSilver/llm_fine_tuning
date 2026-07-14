## 大模型微调实战
### 一、基于SFT的微调
- 硬件资源：RTX 5090 * 1
- 模型选择：Qwen/Qwen3-0.6B
- 数据集选择：keywords_data_train.jsonl、keywords_data_test.jsonl
- 本次训练参考文章：https://huggingface.co/learn/llm-course/chapter11/3

#### 1.1 环境准备
1. GPU准备

在 https://autodl.com/market/list 租用一台 RTX 5090 * 1卡
![](imgs/autodl-rtx5090.png)
显卡配置详情:

![](imgs/rtx5090.png)

2. 配置环境变量

在ipynb文件开头添加
```python
%env HF_ENDPOINT=https://hf-mirror.com
%env HF_HOME=/root/autodl-tmp/hf
```

3. 安装依赖包

```python
pip install transformers, datasets
```
#### 1.2 模型训练
1. 模型准备

见1_sft-train.ipynb文件。
本次选择Qwen/Qwen3-0.6B模型作为基础模型，并下载到本地。

2. 数据集准备

见data目录下的keywords_data_train.jsonl、keywords_data_test.jsonl文件。

3. 模型训练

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

4. 训练结果

训练截图:
![](imgs/sft-train-result.png)

模型训练结果：
![](imgs/qwen3-06b-after-train.png)

#### 1.3 模型推理
见2_sft-infer.ipynb文件。


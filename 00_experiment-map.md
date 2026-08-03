# 实验登记表 — 大模型微调受控实验体系

> 本文档是全部 17 个实验的结构化索引和复现指南。核心结论与深度分析见 [README.md](README.md)。
>
> **Phase 1-5（Exp 1-12）**：微调方法与超参科学 | **Phase 6（Exp 13-14）**：理论基础与 DPO 对齐 | **Phase 7（Exp 15-17）**：部署与评估

---

## 全局实验控制政策

| 控制项 | 取值 | 说明 |
|--------|------|------|
| 任务与数据 | keywords_data_train.jsonl (49,500) / test.jsonl (500) | 测试集冻结，仅最终评估时使用 |
| 序列长度 | 512 | 统一为标准，消除隐藏变量 |
| 随机种子 | 42 | 数据重排、模型初始化全部统一 |
| 优化器/调度 | AdamW, linear warmup 50 步 | 除被扫超参外全部固定 |
| 训练骨架 | max_steps=1000, batch=4, lr=5e-5, bf16 | 基线配置，被消融实验局部覆盖 |
| 硬件 | Phase 1-4: RTX 5090 ×1; Phase 5: H800(80G) ×4 | 阶段内固定，保证横向可比 |
| 评估指标 | Eval Loss / EM / Token-F1 / 格式合规率 / 峰值显存 / 吞吐 | 脚本自动记录到 `results/` |

## 评估指标定义

| 指标 | 计算方式 | 说明 |
|------|---------|------|
| EM | 标准化后与参考完全相等 | 分号统一、关键词排序后比对 |
| Token-F1 | 分号切分 → P/R/F1 | 容忍同义词等价但拼写不同的情况 |
| 格式合规率 | 无自然语言前缀、无话术、可干净切分 | 衡量"模型是否学会了任务格式" |
| Bootstrap CI | 1000 次 paired 重采样，95% CI | 判断方法间差异是否统计显著 |

---

## 12 个实验总览

| Phase | Exp# | 科学问题 | 方法 | 受控变量 | 变化变量 | 代码 | GPU 成本 |
|-------|------|---------|------|---------|---------|------|---------|
| 1 | 1 | 0.6B 全参 SFT 能学会关键词抽取吗？ | SFT full | — | — | `1_sft-train.ipynb` | ~15 min |
| 2 | 2 | 同一基座下 LoRA 与全参差距多少？ | LoRA-0.6B | 数据/步数/超参 | 参数更新机制(r=4) | `scripts/sweep_lora.py` | ~10 min |
| 2 | 3 | 8B-LoRA vs 0.6B-全参：规模与效率权衡 | LoRA-8B | LoRA 配置(r=4) | 基座规模(8B vs 0.6B) | `3_sft-LoRA-train.ipynb` | ~40 min |
| 3 | 4 | QLoRA vs LoRA：4-bit 量化的精度代价 | QLoRA-8B | LoRA 配置/超参 | 量化(nf4+double) | `5_sft-QLoRA-train.ipynb` | ~50 min |
| 3 | 5 | 量化类型的各自贡献(nf4/fp4/8bit/double_quant) | QLoRA-8B | LoRA 配置/超参 | 量化格式 | `scripts/sweep_lora.py` | ~3 hr |
| 4 | 6 | LoRA rank 多大就够了？ | LoRA-8B | 数据/超参 | r ∈ {4,8,16,32} | `scripts/sweep_lora.py` | ~3 hr |
| 4 | 7 | 学习率和 batch size 的最优区间 | LoRA-8B | 数据/rank | lr/batch | `scripts/sweep_lora.py` | ~5 hr |
| 4 | 8 | 什么时候开始过拟合？ | LoRA-8B | 5k 数据/rank | max_steps | `scripts/sweep_lora.py` | ~3 hr |
| 4 | 9 | unsloth 提速来自框架还是配置？ | unsloth-8B | LoRA 配置对齐(r=4) | 框架 | `7b_sft-unsloth-matched-train.ipynb` | ~40 min |
| 5 | 10 | 数据量加到多大才饱和？ | LoRA-8B | 步数/超参 | N ∈ {1k..49.5k} | `scripts/subsample_data.py` | ~4 hr |
| 5 | 11 | ZeRO 各阶段在显存/吞吐/收敛上的真实代价 | Full-8B | 数据/epoch/lr | ZeRO{1,2,3}×GPU{2,4} | `8_sft-full-deepspeed.py` | ~15 hr |
| 5 | 12 | 同数据同任务 5 方法全维度横向对比 | DeepSpeed ZeRO3 | keywords/1000步 | 方法（补齐总表） | `8b_sft-deepspeed-zeRO3-keywords.py` | ~1 hr |

**总计：12 个实验，~35 GPU 小时。**

---

## Phase 6-7 扩展实验（Exp 13-17）

| Phase | Exp# | 科学问题 | 方法 | 变化维度 | 代码 | GPU 成本 |
|-------|------|---------|------|---------|------|---------|
| 6 | 13 | RoPE/GQA/SwiGLU/MoE 各自解决了什么问题？ | 手写实现+验证 | 理论理解 | `exp13-theory-foundation.ipynb` | 0 |
| 6 | 14 | DPO 能否在 SFT 基础上进一步提升 keywords 质量？ | TRL DPOTrainer | DPO beta / 偏好数据构造 | `exp14-dpo-train.ipynb` | ~3 hr |
| 7 | 15 | 如何将微调模型部署为高性能 API 服务？ | vLLM + OpenAI API | 并发数 / GPU 利用率 | `exp15-vllm-deploy.ipynb` | ~2 hr |
| 7 | 16 | 部署后的模型能力与性能如何量化评估？ | EvalScope eval + perf | 并发水平 / 评测数据集 | `exp16-evalscope-benchmark.ipynb` | ~3 hr |
| 7 | 17 | 如何实现从训练到部署的全流程自动化？ | e2e pipeline | 流程集成 | `exp17-e2e-integration.ipynb` | ~2 hr |

**Exp 13-17 新增总计：~10 GPU 小时（AutoDL 按需）。**

**全部 17 个实验：~45 GPU 小时。**

---

### Phase 6-7 新增代码

- `exp13-theory-foundation.ipynb` — RoPE/GQA/SwiGLU/MoE 手写实现与可视化
- `exp14-dpo-train.ipynb` — DPO 偏好对齐训练（TRL DPOTrainer）
- `exp15-vllm-deploy.ipynb` — vLLM 模型部署与 API 测试
- `exp16-evalscope-benchmark.ipynb` — EvalScope 基准评测 + 压力测试
- `exp17-e2e-integration.ipynb` — 端到端集成项目
- `scripts/prepare_dpo_data.py` — DPO 偏好数据自动构造
- `scripts/e2e_pipeline.sh` — 一键全流程自动化脚本

---

## 核心代码索引

### 基础实验（保留现有 notebook）
- `1_sft-train.ipynb` / `2_sft-inference.ipynb` — Exp 1：0.6B 全参 SFT 基线
- `3_sft-LoRA-train.ipynb` / `4_sft-LoRA-inference.ipynb` — Exp 3：8B LoRA
- `5_sft-QLoRA-train.ipynb` / `6_sft-QLoRA-inference.ipynb` — Exp 4：8B QLoRA
- `7_sft-unsloth-train.ipynb` — Exp 9：unsloth（基准）

### 新增脚本（自动化消融）
- `scripts/common.py` — 公共配置、种子、显存/耗时采集、结果持久化
- `scripts/metrics.py` — EM/Token-F1/格式合规率/bootstrap CI
- `scripts/eval_harness.py` — 统一推理评估管线
- `scripts/sweep_lora.py` — 配置驱动超参扫描（rank/lr/batch/quant/dropout/overfit）
- `scripts/subsample_data.py` — 数据规模消融的种子化子采样
- `scripts/make_report.py` — 从 `results/*.json` 自动生成全部 Markdown 对比表

### 新增 notebook（教学展示）
- `2b_sft-LoRA-06B-train.ipynb` — Exp 2 教学版：同基座 LoRA vs 全参受控对比
- `7b_sft-unsloth-matched-train.ipynb` — Exp 9 教学版：unsloth 归因分析
- `10_eval-report.ipynb` — 评估与可视化教学版

### 规模化
- `8_sft-full-deepspeed.py` — Exp 11：DeepSpeed ZeRO1/2/3（psychology 数据）
- `8b_sft-deepspeed-zeRO3-keywords.py` — Exp 12：补齐 keywords 数据版本

---

## 复现命令

```bash
# 1. 生成数据子集（Exp 10 数据准备）
python scripts/subsample_data.py

# 2. 运行超参扫描（Phase 4，需 GPU）
python scripts/sweep_lora.py --mode rank     # Exp 6
python scripts/sweep_lora.py --mode lr       # Exp 7a
python scripts/sweep_lora.py --mode batch    # Exp 7b
python scripts/sweep_lora.py --mode dropout  # Exp 6b
python scripts/sweep_lora.py --mode quant    # Exp 5
python scripts/sweep_lora.py --mode overfit  # Exp 8

# 3. 生成报告表格
python scripts/make_report.py               # 全部表格输出到 stdout
python scripts/make_report.py --table 1     # 只生成算法横向总表
python scripts/make_report.py --output report.md  # 保存到文件

# 4. 构造 DPO 偏好数据
python scripts/prepare_dpo_data.py --eval_json results/phase6/sft_eval.json

# 5. 端到端流水线
bash scripts/e2e_pipeline.sh
```

#!/bin/bash
# ============================================================
# 大模型微调端到端流水线
# 从 SFT 到部署的完整自动化流程
#
# 用法:
#   bash scripts/e2e_pipeline.sh
#
# 前置条件:
#   - AutoDL 实例（RTX 5090 或更高）
#   - 已安装: transformers, peft, trl, datasets, vllm, evalscope
#   - data/keywords_data_train.jsonl 和 test.jsonl 存在
# ============================================================
set -e

# ---- 配置 ----
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf
export BASE_MODEL=Qwen/Qwen3-8B
export OUTPUT_ROOT=/root/autodl-tmp/sft/Qwen3-8B
export LOG_DIR=logs

mkdir -p ${LOG_DIR} ${OUTPUT_ROOT} results/phase6 results/phase7

echo "=========================================="
echo " 大模型微调端到端流水线"
echo " Phase: SFT → DPO → vLLM → EvalScope"
echo "=========================================="

# ============================================================
# Step 1: 数据准备
# ============================================================
echo ""
echo "[Step 1/6] 数据准备..."
python scripts/subsample_data.py
echo "✅ 数据准备完成"

# ============================================================
# Step 2: SFT 训练 (LoRA-8B, r=8)
# ============================================================
echo ""
echo "[Step 2/6] SFT 训练 — LoRA r=8, Qwen3-8B..."
echo "⚠️  此步骤需在 GPU 上手动执行 exp3-sft-LoRA-train-8B.ipynb（r=8）"
echo "   或运行: python scripts/sweep_lora.py --mode rank"
echo "✅ SFT 训练（需手动确认完成）"

# ============================================================
# Step 3: SFT 评估 → 生成 DPO 偏好数据
# ============================================================
echo ""
echo "[Step 3/6] 评估 SFT 模型 + 构造 DPO 偏好数据..."
python scripts/eval_harness.py \
    --model_path ${OUTPUT_ROOT}/sft-LoRA/best \
    --test_data data/keywords_data_test.jsonl \
    --output results/phase6/sft_eval.json

python scripts/prepare_dpo_data.py \
    --eval_json results/phase6/sft_eval.json \
    --output_dir data/dpo_keywords
echo "✅ DPO 数据构造完成"

# ============================================================
# Step 4: DPO 训练
# ============================================================
echo ""
echo "[Step 4/6] DPO 偏好对齐训练..."
echo "⚠️  此步骤需在 GPU 上手动执行 exp14-dpo-train.ipynb"
echo "   或用: jupyter nbconvert --to notebook --execute exp14-dpo-train.ipynb"
echo "✅ DPO 训练（需手动确认完成）"

# ============================================================
# Step 5: 权重合并 + vLLM 部署
# ============================================================
echo ""
echo "[Step 5/6] 合并权重 + 启动 vLLM 服务..."

# 合并 LoRA
python -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

model = AutoModelForCausalLM.from_pretrained(
    '${BASE_MODEL}',
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
lora_path = '${OUTPUT_ROOT}/dpo-keywords/best'
if not os.path.exists(lora_path):
    # Fallback: 使用 SFT 模型
    lora_path = '${OUTPUT_ROOT}/sft-LoRA/best'
    print(f'DPO 模型未找到，回退到 SFT: {lora_path}')

model = PeftModel.from_pretrained(model, lora_path)
merged = model.merge_and_unload()
merged_path = '${OUTPUT_ROOT}/merged-for-deploy'
merged.save_pretrained(merged_path)

tokenizer = AutoTokenizer.from_pretrained('${BASE_MODEL}', trust_remote_code=True)
tokenizer.save_pretrained(merged_path)
print(f'合并后模型已保存到: {merged_path}')
"

# 启动 vLLM
echo "启动 vLLM 服务..."
nohup vllm serve ${OUTPUT_ROOT}/merged-for-deploy \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 512 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 32 \
    > ${LOG_DIR}/vllm.log 2>&1 &

VLLM_PID=$!
echo "vLLM PID: ${VLLM_PID}"

# 等待就绪
echo "等待 vLLM 服务就绪..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ vLLM 服务就绪（耗时 ${i}s）"
        break
    fi
    sleep 2
done

# ============================================================
# Step 6: EvalScope 评估
# ============================================================
echo ""
echo "[Step 6/6] EvalScope 系统化评估..."

# 基准评测
echo "运行基准评测 (gsm8k)..."
evalscope eval \
    --model Qwen3-8B-deploy \
    --api-url http://127.0.0.1:8000/v1/chat/completions \
    --eval-type openai_api \
    --datasets gsm8k \
    --limit 200 \
    2>&1 | tee ${LOG_DIR}/benchmark.log

# 压力测试
echo "运行压力测试..."
evalscope perf \
    --url http://127.0.0.1:8000/v1/chat/completions \
    --parallel 1,5,10,20 \
    --number 100 \
    --model Qwen3-8B-deploy \
    --api openai \
    2>&1 | tee ${LOG_DIR}/perf.log

echo "✅ 评估完成"

# ============================================================
# 清理
# ============================================================
echo ""
echo "=========================================="
echo " 🎉 端到端流水线全部完成！"
echo ""
echo " 模型 API: http://localhost:8000/v1/chat/completions"
echo " vLLM 日志: ${LOG_DIR}/vllm.log"
echo " 评测日志: ${LOG_DIR}/benchmark.log ${LOG_DIR}/perf.log"
echo " 模型路径: ${OUTPUT_ROOT}/merged-for-deploy"
echo ""
echo " 测试命令:"
echo "   curl http://localhost:8000/v1/chat/completions \\"
echo "     -H \"Content-Type: application/json\" \\"
echo "     -d '{\"model\":\"Qwen3-8B-deploy\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}'"
echo "=========================================="

# 停止 vLLM（可选，如需保持运行则注释掉下面这行）
# kill ${VLLM_PID}

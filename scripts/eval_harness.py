"""
批量评估工具 — 对微调后模型在 keywords 测试集上跑标准推理。

功能：
- 加载 merged 模型（或 base+Lora adapter）
- 统一推理参数：max_new_tokens=128, do_sample=False（贪心解码可复现）
- 剥离 Qwen3 thinking 块（token id 151668 = `<｜end▁of▁thinking｜>`）
- 记录每样本耗时与输出
- 输出 JSON 供 metrics.py 消费
"""

import json
import os
import time
from pathlib import Path

# === AutoDL 国内环境：使用 HF 镜像 ===
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(
    model_path: str,
    base_model: str | None = None,
    dtype: torch.dtype = torch.float16,
    device_map: str = "auto",
):
    """
    加载模型和分词器。

    - 不带 --base_model：加载已合并的完整模型
    - 带 --base_model：加载基座模型 + LoRA adapter → 合并
    """
    if base_model:
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
            device_map=None,            # adapter 路径下避免 accelerate hook 冲突
            trust_remote_code=True,
        ).cuda()
        model = PeftModel.from_pretrained(base, model_path)
        # DPOTrainer 残留的 accelerate hook 会导致 merge 报错，先移除
        try:
            model = model.merge_and_unload()
        except RuntimeError:
            import accelerate
            model = accelerate.utils.remove_hook_from_module(model)
            model = model.merge_and_unload()
        if model.generation_config is not None:
            model.generation_config.max_length = None
            model.generation_config.top_k = None
        model.eval()
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=None,        # merged 模型单卡够用，不开 accelerate 避免 hook 冲突
        trust_remote_code=True,
    ).cuda()                    # device_map=None 时默认 CPU，手动移 GPU
    # 清掉 unsloth 自带的 max_length/top_k，避免每次 generate 抛出警告
    if model.generation_config is not None:
        model.generation_config.max_length = None
        model.generation_config.top_k = None
    model.eval()
    return model, tokenizer


def build_prompt(messages: list[dict], tokenizer) -> str:
    """使用模型的 chat_template 构建推理 prompt，关闭 thinking"""
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    # fallback：手动拼接
    prompt_parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            prompt_parts.append(f"<|im_start|>user\n{content}<|im_end|>")
        elif role == "assistant":
            prompt_parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    return "\n".join(prompt_parts)


def parse_output(generated_ids: list[int], input_len: int, tokenizer) -> str:
    """
    解析生成输出：剥离输入 token + thinking 块。

    Qwen3: thinking 块以 token 151668 (响应) 结束。
    tokenizer.decode 可能不是精确的字符串，因此我们用 token id 维度的截断。
    """
    output_ids = generated_ids[input_len:]

    # 找到 151668（响应token）的位置，剥离 thinking
    THINK_END_ID = 151668
    try:
        # 从后往前找 响应 token
        idx = len(output_ids) - output_ids[::-1].index(THINK_END_ID)
        # 取 响应 后的内容
        content_ids = output_ids[idx:]
    except ValueError:
        content_ids = output_ids

    content = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
    return content


def run_evaluation(
    model,
    tokenizer,
    test_data_path: str,
    max_new_tokens: int = 128,
    device: str = "cuda",
) -> list[dict]:
    """
    对测试集运行批量评估。

    Args:
        model: 已加载的模型
        tokenizer: 分词器
        test_data_path: keywords_data_test.jsonl 路径（500 条）
        max_new_tokens: 最大生成 token 数
        device: 推理设备

    Returns:
        每条测试样本的 {"question": ..., "reference": ..., "prediction": ..., "time_seconds": ...}
    """
    # 加载测试数据
    test_samples = []
    with open(test_data_path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line.strip())
            conversation = sample["conversation"]
            # 取最后一轮 user 问题和 assistant 回答
            user_msg = conversation[0]["human"]
            assistant_msg = conversation[0]["assistant"]
            test_samples.append({
                "question": user_msg,
                "reference": assistant_msg,
            })

    results = []
    for i, sample in enumerate(test_samples):
        messages = [
            {"role": "user", "content": sample["question"]},
        ]
        text = build_prompt(messages, tokenizer)
        inputs = tokenizer([text], return_tensors="pt").to(device)

        start = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - start

        generated_ids_list = generated_ids[0].tolist()
        input_len = len(inputs.input_ids[0])
        prediction = parse_output(generated_ids_list, input_len, tokenizer)

        results.append({
            "index": i,
            "question": sample["question"][:200],  # 截取前 200 字符供记录
            "reference": sample["reference"],
            "prediction": prediction,
            "time_seconds": round(elapsed, 3),
        })

        if (i + 1) % 100 == 0:
            print(f"  评估进度: {i + 1}/{len(test_samples)}")

    return results


def save_eval_results(results: list[dict], output_path: str):
    """保存评估原始结果到 JSON"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"评估结果已保存: {output_path}")


def load_eval_results(input_path: str) -> list[dict]:
    """加载评估原始结果"""
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# CLI 入口
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="批量评估微调模型在 keywords 测试集上的表现")
    parser.add_argument("--model_path", type=str, required=True, help="合并模型路径 或 LoRA adapter 路径（需配合 --base_model）")
    parser.add_argument("--base_model", type=str, default=None, help="基座模型路径（加载 LoRA adapter 时必须指定）")
    parser.add_argument("--test_data", type=str, default="data/keywords_data_test.jsonl", help="测试数据路径")
    parser.add_argument("--output", type=str, required=True, help="评估结果 JSON 输出路径")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--dtype", type=str, default="float16", help="模型加载精度")
    args = parser.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map.get(args.dtype, torch.float16)

    print(f"加载模型: {args.model_path}")
    if args.base_model:
        print(f"  基座模型: {args.base_model}")
    model, tokenizer = load_model(args.model_path, base_model=args.base_model, dtype=dtype)

    print(f"开始评估: {args.test_data}")
    results = run_evaluation(
        model, tokenizer,
        test_data_path=args.test_data,
        max_new_tokens=args.max_new_tokens,
    )

    save_eval_results(results, args.output)

    # 快速汇总
    predictions = [r["prediction"] for r in results]
    references = [r["reference"] for r in results]

    from metrics import evaluate_all
    metrics = evaluate_all(predictions, references)
    print(f"\n评估完成 ({len(results)} 条):")
    print(f"  EM: {metrics['em']:.2%}")
    print(f"  Token-F1: {metrics['token_f1']:.2%}")
    print(f"  格式合规率: {metrics['format_compliance']:.2%}")


if __name__ == "__main__":
    main()

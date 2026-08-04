#!/usr/bin/env python3
"""
DPO 偏好数据构造脚本 V2 — 基于基座模型生成 rejected 样本。

策略：
  chosen  = 训练数据参考答案（干净的关键词格式）
  rejected = 基座模型（未微调）对同一 prompt 的输出（大段自然语言）

这样构造的偏好对信号清晰：
  - chosen：简洁分号分隔
  - rejected：冗长自然语言段落

用法：
    python scripts/prepare_dpo_data_v2.py \
        --train_data data/keywords_data_train.jsonl \
        --test_data data/keywords_data_test.jsonl \
        --output_dir data/dpo_keywords_v2 \
        --max_samples 500
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def strip_think(text: str) -> str:
    """剥离 <think>...</think> 块，只保留实际输出。"""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def is_good_keyword_format(text: str) -> bool:
    """
    检查文本是否是干净的关键词格式：
    - 只含分号分隔的关键词（中英文、数字）
    - 不含句号、冒号、换行等自然语言特征
    - 长度合理（< 200 字符）
    """
    text = strip_think(text)
    if len(text) > 200:
        return False
    if len(text) < 2:
        return False
    # 包含句号、冒号说明是自然语言
    if "。" in text or "：" in text or "，" in text:
        return False
    if "\n" in text:
        return False
    return True


def extract_prompt(conversation: list) -> str:
    """从对话数据中提取 user prompt。"""
    for item in conversation:
        if item.get("role") == "user":
            return item["content"]
        if "human" in item:
            return item["human"]
    # fallback: 第一个消息的 human 部分
    return conversation[0].get("human", "")


def generate_base_model_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    batch_size: int = 16,
) -> list[str]:
    """用基座模型批量生成回答。基座模型没微调过，会输出大段自然语言。"""
    responses = []
    total_batches = (len(prompts) + batch_size - 1) // batch_size

    for i in range(0, len(prompts), batch_size):
        t0 = time.time()
        batch = prompts[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                          max_length=400).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,         # 128 足够区分自然语言 vs 关键词格式
                do_sample=False,            # 贪心解码最快
                pad_token_id=tokenizer.eos_token_id,
            )

        # batch_decode 比逐个 decode 快 10×+
        full_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for prompt, full in zip(batch, full_texts):
            response = full[len(prompt):].strip()
            responses.append(response)

        elapsed = time.time() - t0
        batch_num = i // batch_size + 1
        if batch_num % 10 == 0 or batch_num == 1:
            rate = len(batch) / elapsed if elapsed > 0 else 0
            print(f"  batch {batch_num}/{total_batches} | {elapsed:.1f}s | {rate:.1f} samples/s | "
                  f"累计 {len(responses)} 条")

    return responses


def prepare_dpo_data_v2(
    train_data_path: str,
    test_data_path: str,
    output_dir: str,
    max_samples: int = 500,
    seed: int = 42,
    model_name: str = "Qwen/Qwen3-8B",
):
    """
    Args:
        train_data_path: 训练数据 JSONL（keywords_data_train.jsonl）
        test_data_path: 测试数据 JSONL（keywords_data_test.jsonl）
        output_dir: 输出目录
        max_samples: 最多采样多少条构造偏好对（基座推理太慢）
        seed: 随机种子
        model_name: 基座模型名称
        train_test_split: DPO 训练/测试集划分比例
    """
    random.seed(seed)
    torch.manual_seed(seed)

    # ---- 1. 加载训练数据 ----
    print(f"加载训练数据: {train_data_path}")
    with open(train_data_path, "r", encoding="utf-8") as f:
        raw_data = [json.loads(line) for line in f]

    # 采样（全量 49.5k 太大，采样足够构造偏好对）
    if len(raw_data) > max_samples:
        raw_data = random.sample(raw_data, max_samples)
    print(f"采样 {len(raw_data)} 条构造偏好对")

    # ---- 2. 提取 prompt 和 reference ----
    entries = []
    for item in raw_data:
        conversation = item.get("conversation", [item])
        prompt = extract_prompt(conversation)
        # 参考答案：分号分隔的关键词
        if isinstance(conversation, list):
            for msg in conversation:
                if msg.get("role") == "assistant":
                    reference = msg["content"]
                    break
                if "assistant" in msg:
                    reference = msg["assistant"]
                    break
            else:
                continue
        else:
            continue

        if not prompt or not reference:
            continue
        if not is_good_keyword_format(reference):
            continue  # 跳过参考答案本身格式不好的

        entries.append({"prompt": prompt, "reference": reference})

    print(f"有效条目: {len(entries)}")

    # ---- 3. 用基座模型一次性生成所有 rejected ----
    print(f"\n加载基座模型: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",          # 自动分配到 GPU
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 收集所有 prompt（train + test，一次推理完）
    train_prompts = [e["prompt"] for e in entries]
    train_refs = [e["reference"] for e in entries]

    # 加载测试数据
    print(f"\n加载测试数据: {test_data_path}")
    with open(test_data_path, "r", encoding="utf-8") as f:
        test_raw = [json.loads(line) for line in f]

    test_entries_raw = []
    for item in test_raw:
        conversation = item.get("conversation", [item])
        prompt = extract_prompt(conversation)
        if isinstance(conversation, list):
            for msg in conversation:
                if msg.get("role") == "assistant":
                    reference = msg["content"]
                    break
                if "assistant" in msg:
                    reference = msg["assistant"]
                    break
            else:
                continue
        else:
            continue
        if not prompt or not reference:
            continue
        if not is_good_keyword_format(reference):
            continue
        test_entries_raw.append({"prompt": prompt, "reference": reference})

    test_prompts = [e["prompt"] for e in test_entries_raw]
    test_refs = [e["reference"] for e in test_entries_raw]

    # 合并所有 prompt，一次生成
    all_prompts = train_prompts + test_prompts
    print(f"基座模型生成 rejected（{len(all_prompts)} 条，train={len(train_prompts)}, test={len(test_prompts)}）...")
    all_responses = generate_base_model_responses(model, tokenizer, all_prompts)

    # 释放模型
    del model
    torch.cuda.empty_cache()

    # 拆分回 train / test
    train_responses = all_responses[:len(train_prompts)]
    test_responses = all_responses[len(train_prompts):]

    # ---- 4. 构造 DPO 偏好对 ----
    def build_pairs(entries_list, refs_list, responses_list, label=""):
        pairs = []
        skipped_good = 0
        skipped_same = 0
        skipped_short = 0
        for entry, ref, rejected_raw in zip(entries_list, refs_list, responses_list):
            chosen = ref
            rejected = strip_think(rejected_raw)
            if len(rejected) < 5:
                skipped_short += 1
                continue
            if is_good_keyword_format(rejected):
                skipped_good += 1
                continue
            if chosen.strip() == rejected.strip():
                skipped_same += 1
                continue
            pairs.append({"prompt": entry["prompt"], "chosen": chosen, "rejected": rejected})
        if label:
            print(f"  [{label}] 有效: {len(pairs)}, 跳过(格式好): {skipped_good}, "
                  f"跳过(相同): {skipped_same}, 跳过(太短): {skipped_short}")
        return pairs

    print(f"\n=== DPO 数据构造结果 ===")
    train_pairs = build_pairs(entries, train_refs, train_responses, "train")
    test_pairs = build_pairs(test_entries_raw, test_refs, test_responses, "test")

    # ---- 5. 保存 ----
    os.makedirs(output_dir, exist_ok=True)

    random.shuffle(train_pairs)
    train_path = os.path.join(output_dir, "train.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for p in train_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    test_path = os.path.join(output_dir, "test.jsonl")
    with open(test_path, "w", encoding="utf-8") as f:
        for p in test_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\n训练集: {train_path} ({len(train_pairs)} 条)")
    print(f"测试集: {test_path} ({len(test_pairs)} 条)")

    # ---- 6. 打印样例 ----
    if train_pairs:
        print("\n========== 训练集样例 ==========")
        s = train_pairs[0]
        print(f"Prompt (前 120 字): {s['prompt'][:120]}...")
        print(f"\n✅ Chosen (参考答案):")
        print(f"   {s['chosen']}")
        print(f"\n❌ Rejected (基座输出):")
        print(f"   {s['rejected'][:200]}")
        print(f"   ... (总长 {len(s['rejected'])} 字符)")


def main():
    parser = argparse.ArgumentParser(description="DPO 偏好数据构造 V2 — 基座模型生成 rejected")
    parser.add_argument("--train_data", default="data/keywords_data_train.jsonl")
    parser.add_argument("--test_data", default="data/keywords_data_test.jsonl")
    parser.add_argument("--output_dir", default="data/dpo_keywords_v2")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B",
                       help="模型名称或本地路径（优先使用 --model_path）")
    parser.add_argument("--model_path", default=None,
                       help="本地模型路径，如 /root/autodl-tmp/hf/... 或 /root/autodl-tmp/models/Qwen3-8B")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 优先使用本地路径
    model_source = args.model_path if args.model_path else args.model_name

    prepare_dpo_data_v2(
        train_data_path=args.train_data,
        test_data_path=args.test_data,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        seed=args.seed,
        model_name=model_source,
    )


if __name__ == "__main__":
    main()

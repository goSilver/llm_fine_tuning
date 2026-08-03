#!/usr/bin/env python3
"""
DPO 偏好数据构造脚本。

从 SFT 模型的评估结果中自动构造 DPO 训练数据：
- chosen = 参考答案（gold）
- rejected = SFT 模型预测输出（与参考不一致的）

用法:
    python scripts/prepare_dpo_data.py \
        --eval_json results/phase2/exp3_lora_8b.json \
        --output_dir data/dpo_keywords \
        --test_size 0.15

输入格式（eval_results JSON）:
    [{"question": "...", "reference": "...", "prediction": "...", ...}, ...]

输出格式（TRL DPOTrainer 所需）:
    {"prompt": "...", "chosen": "...", "rejected": "..."}
"""

import argparse
import json
import os
import random
from pathlib import Path


def prepare_dpo_data(
    eval_json_path: str,
    output_dir: str,
    test_size: float = 0.15,
    seed: int = 42,
    system_prompt: str = "你是一个关键词抽取助手。请严格按格式输出分号分隔的关键词，不要输出任何额外内容。",
    min_diff_chars: int = 2,
) -> None:
    """
    Args:
        eval_json_path: 评估结果 JSON 文件路径
        output_dir: 输出目录
        test_size: 测试集比例
        seed: 随机种子
        system_prompt: 系统提示词
        min_diff_chars: chosen 和 rejected 的最小字符差异，小于此值的认为"几乎相同"而跳过
    """
    random.seed(seed)

    # ---- 1. 加载评估结果 ----
    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    print(f"加载评估结果: {len(eval_results)} 条")

    # ---- 2. 筛选有效偏好对 ----
    dpo_pairs = []
    skipped_same = 0
    skipped_short = 0

    for item in eval_results:
        chosen = item["reference"].strip()
        rejected = item["prediction"].strip()

        # 跳过完全相同或几乎相同的
        if chosen == rejected or abs(len(chosen) - len(rejected)) < min_diff_chars:
            skipped_same += 1
            continue

        # 跳过太短的预测（可能是空输出）
        if len(rejected) < min_diff_chars:
            skipped_short += 1
            continue

        # 构造 prompt
        prompt = item["question"]

        dpo_pairs.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    print(f"有效偏好对: {len(dpo_pairs)} 条")
    print(f"  跳过(完全相同): {skipped_same}")
    print(f"  跳过(输出太短): {skipped_short}")

    # ---- 3. 打乱并划分 train/test ----
    random.shuffle(dpo_pairs)
    split_idx = int(len(dpo_pairs) * (1 - test_size))
    train_pairs = dpo_pairs[:split_idx]
    test_pairs = dpo_pairs[split_idx:]

    # ---- 4. 保存 ----
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.jsonl")
    test_path = os.path.join(output_dir, "test.jsonl")

    for path, pairs in [(train_path, train_pairs), (test_path, test_pairs)]:
        with open(path, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\n保存 DPO 数据:")
    print(f"  训练集: {train_path} ({len(train_pairs)} 条)")
    print(f"  测试集: {test_path} ({len(test_pairs)} 条)")

    # ---- 5. 打印样例 ----
    if train_pairs:
        print("\n--- 样例（训练集第一条）---")
        sample = train_pairs[0]
        print(f"Prompt (前150字):   {sample['prompt'][:150]}...")
        print(f"Chosen (参考):      {sample['chosen']}")
        print(f"Rejected (模型预测): {sample['rejected']}")


def main():
    parser = argparse.ArgumentParser(description="构造 DPO 偏好训练数据")
    parser.add_argument("--eval_json", required=True, help="评估结果 JSON 文件")
    parser.add_argument("--output_dir", default="data/dpo_keywords", help="输出目录")
    parser.add_argument("--test_size", type=float, default=0.15, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--min_diff_chars", type=int, default=2, help="最小字符差异")
    args = parser.parse_args()

    prepare_dpo_data(
        eval_json_path=args.eval_json,
        output_dir=args.output_dir,
        test_size=args.test_size,
        seed=args.seed,
        min_diff_chars=args.min_diff_chars,
    )


if __name__ == "__main__":
    main()

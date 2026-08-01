"""
数据子采样工具 — 用于数据规模消融实验（Exp 10）。

从 keywords_data_train.jsonl 中按不同规模（1k/5k/10k/25k/49.5k）
生成种子化子集，确保各规模是包含关系（大集合包含小集合）。

用法：
    python scripts/subsample_data.py
"""

import json
import random
from pathlib import Path

from common import SEED, set_seed


def load_keywords_data(filepath: str) -> list[dict]:
    """加载 keywords JSONL 数据"""
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    return samples


def subsample(data: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """
    种子化子采样。
    返回的 n 条数据是完整数据的随机子集。
    相同 seed 保证可复现。
    """
    set_seed(seed)
    if n >= len(data):
        return data[:]
    # 先复制再 shuffle，不改变原始数据
    shuffled = data[:]
    random.shuffle(shuffled)  # noqa: S311 — seed is set above
    return shuffled[:n]


def save_subsample(samples: list[dict], output_path: str):
    """保存子采样结果到 JSONL 文件"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"已生成: {output_path} ({len(samples)} 条)")


def main():
    set_seed(SEED)

    data_dir = Path(__file__).resolve().parent.parent / "data"
    output_dir = data_dir / "subsamples"
    output_dir.mkdir(parents=True, exist_ok=True)

    full_data = load_keywords_data(str(data_dir / "keywords_data_train.jsonl"))
    print(f"完整训练集: {len(full_data)} 条")

    # 生成种子化子集（递增包含关系）
    sizes = [
        ("n1k", 1000),
        ("n2k", 2000),
        ("n5k", 5000),
        ("n10k", 10000),
        ("n25k", 25000),
    ]

    cumulative = []
    for name, n in sizes:
        subset = subsample(full_data, n)
        cumulative.append((name, n, subset))
        output_path = output_dir / f"keywords_train_{name}.jsonl"
        save_subsample(subset, output_path)

    # 也输出完整数据的一份副本，保证路径一致
    output_path = output_dir / "keywords_train_full.jsonl"
    save_subsample(full_data, output_path)

    print("\n子采样数据集生成完毕。各规模之间满足包含关系（大集合包含小集合）。")


if __name__ == "__main__":
    main()

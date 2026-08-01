"""
评估指标计算：EM、Token-F1、格式合规率、paired bootstrap 显著性检验。

关键词任务输出格式：分号分隔的关键词列表，如：
    参考：高氟铍矿;配料;熔炼;回收率;脱氟率
    预测：高氟铍矿;配料;熔炼;回收率

指标说明：
- EM (Exact Match)：标准化后完全相等
- Token-F1：分号切分后按关键词 token 级别计算 P/R/F1
- 格式合规率：输出可干净按分号切分、无多余话术的占比
- Bootstrap CI：计算两组间 F1 差值的 95% 置信区间
"""

import math
import re
from collections.abc import Callable

import numpy as np


def _split_keywords(text: str) -> set[str]:
    """将分号分隔的关键词文本切分为标准化词集合。

    处理中文分号(；)、英文分号(;)、混合分隔符。
    过滤空字符串、纯空白符。
    """
    if not text or not text.strip():
        return set()
    # 统一中文分号为英文分号
    text = text.replace("；", ";").replace("；", ";")
    tokens = [t.strip() for t in text.split(";")]
    # 过滤空 token，保留非空关键词
    return {t for t in tokens if t}


def normalize_keywords(text: str) -> str:
    """标准化关键词输出：去前后空白、统一分号、按字母排序后拼接。

    排序拼接是为了让"关键词A;关键词B" 和 "关键词B;关键词A" 匹配，
    避免因顺序差异导致的不公平 EM 惩罚。
    """
    if not text or not text.strip():
        return ""
    keywords = _split_keywords(text)
    return ";".join(sorted(keywords))


def format_compliance(text: str) -> bool:
    """
    判断一条输出是否符合"纯关键词+分号"格式。

    规则：
    1. 输出不包含常见自然语言前缀（如"关键词：""答案："等）
    2. 输出不含换行或自然语言句式
    3. 可以干净地按分号切分为非空关键词

    返回 True 表示格式合规。
    """
    if not text or not text.strip():
        return False

    text = text.strip()
    # 移除常见前缀
    prefixes = ["关键词：", "关键词:", "答案：", "答案:", "Keywords:", "keywords:"]
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):].strip()

    # 不应包含换行或过多自然语言模式
    if "\n" in text:
        return False

    # 检查是否有明显的话术（不以分号分隔的描述性文本）
    narrative_patterns = [
        r"根据", r"综上所述", r"以下", r"以上", r"本文", r"可以", r"因此",
        r"包括", r"主要", r"需要", r"应该",
    ]
    for pat in narrative_patterns:
        if pat in text:
            return False

    # 必须能用分号切分出至少 1 个非空关键词
    keywords = _split_keywords(text)
    return len(keywords) >= 1


def em_score(predictions: list[str], references: list[str]) -> float:
    """Exact Match：标准化后完全相等的比例"""
    if not predictions:
        return 0.0
    correct = sum(
        1 for p, r in zip(predictions, references)
        if normalize_keywords(p) == normalize_keywords(r)
    )
    return correct / len(predictions)


def token_f1_single(prediction: str, reference: str) -> dict[str, float]:
    """单条样本的 Token-F1（按分号切分匹配）。"""
    pred_tokens = _split_keywords(prediction)
    ref_tokens = _split_keywords(reference)

    if not pred_tokens and not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_tokens & ref_tokens)
    precision = tp / len(pred_tokens)
    recall = tp / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def token_f1(predictions: list[str], references: list[str]) -> dict[str, float]:
    """批量 Token-F1：取所有样本的微平均。"""
    if not predictions:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    n = len(predictions)

    for p, r in zip(predictions, references):
        scores = token_f1_single(p, r)
        total_precision += scores["precision"]
        total_recall += scores["recall"]
        total_f1 += scores["f1"]

    return {
        "precision": total_precision / n,
        "recall": total_recall / n,
        "f1": total_f1 / n,
    }


def format_compliance_rate(predictions: list[str]) -> float:
    """格式合规率：预测输出中符合纯关键词格式的比例"""
    if not predictions:
        return 0.0
    return sum(1 for p in predictions if format_compliance(p)) / len(predictions)


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """
    Paired bootstrap 置信区间。

    用于回答："方法 A 和方法 B 在测试集上的 F1 差值是否显著？"

    在同一个测试集上，对样本做有放回重采样（paired），
    计算每次重采样下 A 和 B 的均值差，取 2.5%/97.5% 分位数为 95% CI。

    Args:
        scores_a: 方法 A 在每条测试样本上的分数列表
        scores_b: 方法 B 在每条测试样本上的分数列表
        n_bootstrap: 重采样次数
        alpha: 显著性水平，默认 0.05 对应 95% CI
        seed: 随机种子

    Returns:
        {"mean_diff": float, "ci_lower": float, "ci_upper": float, "significant": bool}
        significant=True 表示 CI 不跨越零点
    """
    rng = np.random.default_rng(seed)
    n = len(scores_a)

    diffs = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        mean_a = np.mean([scores_a[i] for i in indices])
        mean_b = np.mean([scores_b[i] for i in indices])
        diffs.append(mean_a - mean_b)

    diffs = np.array(diffs)
    mean_diff = np.mean(diffs)
    ci_lower = np.percentile(diffs, alpha / 2 * 100)
    ci_upper = np.percentile(diffs, (1 - alpha / 2) * 100)
    # 如果 CI 完全在零点同侧，则差异显著
    significant = (ci_lower > 0) or (ci_upper < 0)

    return {
        "mean_diff": float(mean_diff),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "significant": significant,
    }


def evaluate_all(
    predictions: list[str],
    references: list[str],
) -> dict:
    """
    一站式评估：EM + Token-F1 + 格式合规率。

    Args:
        predictions: 模型输出列表
        references: 参考输出列表

    Returns:
        包含所有指标的字典
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) "
            f"must have the same length"
        )

    em = em_score(predictions, references)
    f1_scores = token_f1(predictions, references)
    format_rate = format_compliance_rate(predictions)

    # 逐样本 F1 分数（用于 bootstrap 对比）
    per_sample_f1 = [
        token_f1_single(p, r)["f1"]
        for p, r in zip(predictions, references)
    ]

    return {
        "em": em,
        "token_f1": f1_scores["f1"],
        "precision": f1_scores["precision"],
        "recall": f1_scores["recall"],
        "format_compliance": format_rate,
        "per_sample_f1": per_sample_f1,
        "n_samples": len(predictions),
    }


def strip_thinking(text: str, think_end_token: str = "<｜end▁of▁thinking｜>") -> str:
    """
    剥离 Qwen3 的 thinking 块，只保留实际回答。

    Qwen3 输出格式: <think>推理内容</think><answer>
    或者: 推理内容<｜end▁of▁thinking｜>实际回答

    此函数同时处理 tokenizer 解码后的文本和 token id 剥离后的文本。
    """
    if not text:
        return text

    # 方法1：按 </think> 标签分割
    if "<｜end▁of▁thinking｜>" in text:
        parts = text.rsplit(" response", 1)
        if len(parts) > 1:
            text = parts[1]

    # 方法2：按 <｜end▁of▁thinking｜> 字符串分割（tokenizer 解码后可能是这个）
    if "<｜end▁of▁thinking｜>" in text:
        parts = text.rsplit(" response", 1)
        if len(parts) > 1:
            text = parts[1]

    return text.strip()

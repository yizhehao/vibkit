"""Markdown report generation for experiments."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from vibkit.experiments.cross_analysis import (
    analyze_dataset_transfer,
    analyze_load_transfer,
    plot_generalization_gap,
)
from vibkit.experiments.runner import ExperimentResults


def _group_by_model_and_mode(
    results: list,
) -> dict[tuple[str, str], list[float]]:
    """Group accuracy values by (model_name, split_mode)."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in results:
        acc = r.metrics.get("accuracy", 0.0)
        grouped[(r.model_name, r.split_mode)].append(acc)
    return grouped


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _md_cell(s: str) -> str:
    """Escape Markdown-special characters in a table cell."""
    return str(s).replace("|", "\\|").replace("\n", " ")


def _fmt_values(values: list[float]) -> str:
    """Format a list of accuracy values; return 'N/A' if empty."""
    return f"{_mean(values):.4f}" if values else "N/A"


def generate_report(
    results: ExperimentResults,
    output_path: str | Path,
    figures_dir: str | Path | None = None,
) -> str:
    """Generate a Markdown experiment report.

    The report includes:
    - Experiment configuration
    - Model performance comparison table
    - Evaluation protocol comparison (segment vs bearing vs cross_load)
    - Generalization analysis (cross-condition gap)
    - Data leakage discussion

    Args:
        results: ExperimentResults instance.
        output_path: Path to write the Markdown report.
        figures_dir: Optional directory for figures (defaults to output's parent).

    Returns:
        The Markdown report content.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(figures_dir) if figures_dir else output_path.parent / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# VibKit Experiment Report\n")
    lines.append(f"Total result entries: {len(results.results)}\n")

    # 1. Experiment configuration.
    lines.append("## 1. Experiment Configuration\n")
    lines.append("```yaml")
    import yaml as _yaml

    lines.append(_yaml.safe_dump(results.config, allow_unicode=True, sort_keys=False).rstrip())
    lines.append("```\n")

    # 2. Model performance comparison table.
    lines.append("## 2. Model Performance Comparison\n")
    grouped = _group_by_model_and_mode(results.results)
    lines.append("| Model | Split Mode | Accuracy | Precision | Recall | F1 | Train Time (s) |")
    lines.append("|-------|------------|----------|-----------|--------|----|----------------|")
    # Aggregate metrics per (model, mode).
    agg: dict[tuple[str, str], dict[str, float]] = {}
    for r in results.results:
        key = (r.model_name, r.split_mode)
        if key not in agg:
            agg[key] = {"accuracy": [], "precision": [], "recall": [], "f1": [], "train_time": []}
        agg[key]["accuracy"].append(r.metrics.get("accuracy", 0.0))
        agg[key]["precision"].append(r.metrics.get("precision", 0.0))
        agg[key]["recall"].append(r.metrics.get("recall", 0.0))
        agg[key]["f1"].append(r.metrics.get("f1", 0.0))
        agg[key]["train_time"].append(r.train_time)
    for (model, mode), vals in sorted(agg.items()):
        lines.append(
            f"| {_md_cell(model)} | {_md_cell(mode)} | {_mean(vals['accuracy']):.4f} | "
            f"{_mean(vals['precision']):.4f} | {_mean(vals['recall']):.4f} | "
            f"{_mean(vals['f1']):.4f} | {_mean(vals['train_time']):.3f} |"
        )
    lines.append("")

    # 3. Evaluation protocol comparison (segment vs bearing vs cross_load).
    lines.append("## 3. 评估协议对比 (Evaluation Protocol Comparison)\n")
    lines.append("下表对比不同评估协议下的平均准确率。注意不同协议的严格程度不同：\n")
    lines.append("| Model | segment (upper bound) | bearing (strict) | cross_load |")
    lines.append("|-------|----------------------|------------------|-----------|")
    models = sorted({m for (m, _) in grouped})
    for model in models:
        seg = _fmt_values(grouped.get((model, "segment"), []))
        bear = _fmt_values(grouped.get((model, "bearing"), []))
        cl = _fmt_values(grouped.get((model, "cross_load"), []))
        lines.append(f"| {_md_cell(model)} | {seg} | {bear} | {cl} |")
    lines.append("")

    # 4. Generalization analysis.
    lines.append("## 4. 泛化性分析 (Generalization Analysis)\n")
    load_analysis = analyze_load_transfer(results)
    lines.append(
        "跨工况泛化性分析比较同一工况内的准确率（segment，上界）与跨工况准确率"
        "（cross_load，下界）。准确率下降幅度越大，说明模型对工况变化越敏感。\n"
    )
    lines.append("| Model | Segment Acc | Cross-load Acc | Generalization Gap |")
    lines.append("|-------|-------------|----------------|-------------------|")
    for model, vals in sorted(load_analysis["by_model"].items()):
        lines.append(
            f"| {model} | {vals['segment_accuracy']:.4f} | "
            f"{vals['cross_load_accuracy']:.4f} | {vals['generalization_gap']:.4f} |"
        )
    lines.append("")
    # Generate gap figure.
    gap_path = figures_dir / "generalization_gap.png"
    try:
        plot_generalization_gap(results, gap_path)
        try:
            rel = gap_path.relative_to(output_path.parent).as_posix()
        except ValueError:
            rel = str(gap_path)
        lines.append(f"![Generalization Gap]({rel})\n")
    except Exception as e:  # noqa: BLE001
        lines.append(f"_Generalization gap plot skipped: {e}_\n")

    dataset_analysis = analyze_dataset_transfer(results)
    if dataset_analysis["by_model"]:
        lines.append("### Cross-dataset transfer\n")
        lines.append("| Model | Cross-dataset Accuracy |")
        lines.append("|-------|----------------------|")
        for model, acc in sorted(dataset_analysis["by_model"].items()):
            lines.append(f"| {model} | {acc:.4f} |")
        lines.append("")

    # 5. Data leakage discussion.
    lines.append("## 5. 数据泄露讨论 (Data Leakage Discussion)\n")
    lines.append(
        "在振动信号故障诊断实验中，**数据泄露 (data leakage)** 是导致模型性能"
        "被高估的常见陷阱。本框架提供四种评估协议，其数据泄露风险与评估严格度"
        "如下：\n\n"
        "- **segment_split（分段划分）**：随机划分信号片段，但来自同一轴承/工况"
        "的相邻或重叠片段可能同时出现在训练集与测试集。这会导致信息泄露，准确率"
        "被显著高估，仅应作为**乐观上界**参考，不能作为模型真实泛化能力的依据。\n\n"
        "- **bearing_split（轴承级划分）**：将同一轴承的所有片段放入同一个集合，"
        "彻底消除轴承内泄露。这是严格评估模式，反映模型对**未见轴承**的泛化能力，"
        "推荐作为主评估协议。\n\n"
        "- **cross_load_split（跨工况划分）**：训练与测试使用不同负载（如不同 RPM），"
        "评估模型对**工况变化**的鲁棒性。准确率通常显著低于同工况评估。\n\n"
        "- **cross_dataset_split（跨数据集划分）**：训练与测试使用不同数据集，"
        "评估最严格的跨域泛化能力。\n\n"
        "**结论**：仅报告 segment_split 准确率会严重高估模型性能。研究者应至少"
        "同时报告 bearing_split 与 cross_load_split 结果，并分析泛化性差距，"
        "才能客观评估模型的工业部署价值。后续可通过域自适应 (domain adaptation) "
        "与迁移学习 (transfer learning) 缩小泛化性差距。\n"
    )

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")
    return content

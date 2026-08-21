"""Turn machine-readable experiment metrics into a concise Markdown appendix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def generate_results_report(output_dir: str | Path) -> Path:
    """Generate a results-only report from completed stages; never fabricate data."""

    root = Path(output_dir)
    lines = [
        "# Measured experiment results",
        "",
        "> This file is generated only from JSON artifacts produced by the code.",
        "",
    ]
    baseline_file = root / "baseline_metrics.json"
    if baseline_file.exists():
        lines.extend(["## Clean baseline", "", "| Architecture | Accuracy | Top-5 | Macro accuracy |", "|---|---:|---:|---:|"])
        for architecture, metrics in _read(baseline_file).items():
            lines.append(
                f"| {architecture} | {_percent(metrics['accuracy'])} | "
                f"{_percent(metrics['top5_accuracy'])} | {_percent(metrics['macro_accuracy'])} |"
            )
        lines.append("")
    for architecture in ("resnet34", "mobilenet_v2"):
        attack_file = root / f"attack_sweep_{architecture}.json"
        if attack_file.exists():
            lines.extend(
                [
                    f"## Attack sweep: {architecture}",
                    "",
                    "| Attack | epsilon | Accuracy | Conditional ASR | mean L2 | mean L-inf |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for row in _read(attack_file):
                lines.append(
                    f"| {row['attack']} | {row['epsilon']:.5f} | "
                    f"{_percent(row['attacked_accuracy'])} | "
                    f"{_percent(row['attack_success_rate'])} | {row['mean_l2']:.4f} | "
                    f"{row['mean_linf']:.5f} |"
                )
            lines.append("")
    showdown_file = root / "showdown_metrics.json"
    if showdown_file.exists():
        lines.extend(
            [
                "## Defense showdown",
                "",
                "| Architecture | Model | Selected attack | Clean accuracy | Attacked accuracy | Conditional ASR |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for architecture, models in _read(showdown_file).items():
            attack_name = models["selected_attack"]
            for model_name in ("original", "hardened"):
                metrics = models[model_name]
                lines.append(
                    f"| {architecture} | {model_name} | {attack_name} | "
                    f"{_percent(metrics['clean']['accuracy'])} | "
                    f"{_percent(metrics['attack']['attacked_accuracy'])} | "
                    f"{_percent(metrics['attack']['attack_success_rate'])} |"
                )
        lines.append("")
    if len(lines) == 4:
        lines.append("No completed experiment JSON files were found. Run the pipeline first.")
    path = root / "RESULTS.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

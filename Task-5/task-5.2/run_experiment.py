#!/usr/bin/env python3
"""Command-line entry point for all five phases of Task 5.2."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from adv_pipeline.config import ExperimentConfig, resolve_device, seed_everything
from adv_pipeline.data import DataBundle, build_datasets, build_loaders
from adv_pipeline.evaluation import evaluate_attack, evaluate_clean, epsilon_sweep
from adv_pipeline.models import (
    build_model,
    load_checkpoint,
    save_checkpoint,
    target_layer,
    trainable_parameter_summary,
)
from adv_pipeline.reporting import generate_results_report
from adv_pipeline.training import fit_model
from adv_pipeline.visualization import (
    defense_comparison_figure,
    find_successful_attack,
    forensic_figure,
    plot_attack_sweep,
    plot_training_history,
)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def checkpoint_path(config: ExperimentConfig, kind: str, architecture: str) -> Path:
    return config.output_path / "checkpoints" / f"{kind}_{architecture}.pt"


def prepare(config: ExperimentConfig) -> tuple[DataBundle, dict[str, Any]]:
    config.validate()
    seed_everything(config.seed)
    config.output_path.mkdir(parents=True, exist_ok=True)
    config.save(config.output_path / "config.json")
    bundle = build_datasets(config)
    loaders = build_loaders(bundle, config)
    write_json(
        config.output_path / "dataset_summary.json",
        {
            "dataset": config.dataset,
            "num_classes": bundle.num_classes,
            "class_names": bundle.class_names,
            "split_sizes": {name: len(getattr(bundle, name)) for name in ("train", "val", "test")},
        },
    )
    return bundle, loaders


def train_baselines(
    config: ExperimentConfig,
    device: torch.device,
    force: bool = False,
) -> dict[str, Any]:
    bundle, loaders = prepare(config)
    metrics: dict[str, Any] = {}
    for architecture in config.architectures:
        path = checkpoint_path(config, "baseline", architecture)
        if path.exists() and not force:
            print(f"Reusing {path}; pass --force to retrain")
            model, _ = load_checkpoint(path, device)
        else:
            print(f"Training baseline {architecture} on {device}")
            model = build_model(architecture, bundle.num_classes, config.pretrained).to(device)
            summary = trainable_parameter_summary(model)
            print(
                f"parameters: {summary['trainable']:,} trainable / {summary['total']:,} total "
                f"({100 * summary['trainable_fraction']:.2f}%)"
            )
            result = fit_model(
                model,
                loaders["train"],
                loaders["val"],
                device,
                config.baseline_epochs,
                config.learning_rate,
                config.weight_decay,
                config.patience,
            )
            save_checkpoint(
                path,
                model,
                architecture,
                bundle.num_classes,
                bundle.class_names,
                {"kind": "baseline", "history": result.history, "config": asdict(config)},
            )
            write_json(config.output_path / f"history_baseline_{architecture}.json", result.history)
            plot_training_history(
                result.history,
                config.output_path / "figures" / f"training_baseline_{architecture}.png",
            )
        metrics[architecture] = evaluate_clean(
            model, loaders["test"], device, bundle.num_classes, config.max_eval_batches
        )
        print(f"{architecture} clean test accuracy={metrics[architecture]['accuracy']:.4f}")
        del model
    write_json(config.output_path / "baseline_metrics.json", metrics)
    return metrics


def evaluate_attacks(
    config: ExperimentConfig,
    device: torch.device,
    attacks: list[str],
) -> dict[str, list[dict[str, Any]]]:
    _bundle, loaders = prepare(config)
    all_results: dict[str, list[dict[str, Any]]] = {}
    for architecture in config.architectures:
        path = checkpoint_path(config, "baseline", architecture)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run the train stage first")
        model, _ = load_checkpoint(path, device)
        rows = epsilon_sweep(
            model,
            loaders["test"],
            device,
            attacks,
            config.epsilon_values,
            config.pgd_steps,
            config.pgd_step_size,
            config.max_eval_batches,
        )
        write_json(config.output_path / f"attack_sweep_{architecture}.json", rows)
        plot_attack_sweep(
            rows,
            config.output_path / "figures" / f"attack_sweep_{architecture}.png",
            f"{architecture}: accuracy under white-box attack",
        )
        all_results[architecture] = rows
        del model
    return all_results


def _strongest_attack(config: ExperimentConfig, architecture: str) -> str:
    """Select the empirically lowest-accuracy attack at the defense budget."""

    path = config.output_path / f"attack_sweep_{architecture}.json"
    if not path.exists():
        return "pgd"
    rows = json.loads(path.read_text(encoding="utf-8"))
    nearby = sorted(rows, key=lambda row: abs(float(row["epsilon"]) - config.defense_epsilon))
    nearest_epsilon = nearby[0]["epsilon"]
    candidates = [row for row in nearby if row["epsilon"] == nearest_epsilon]
    # Prefer the iterative PGD attack when measured accuracies tie.
    preference = {"pgd": 0, "fgsm": 1, "jsma": 2}
    return str(
        min(
            candidates,
            key=lambda row: (row["attacked_accuracy"], preference.get(row["attack"], 9)),
        )["attack"]
    )


def harden_models(
    config: ExperimentConfig,
    device: torch.device,
    force: bool = False,
) -> dict[str, Any]:
    bundle, loaders = prepare(config)
    showdown: dict[str, Any] = {}
    for architecture in config.architectures:
        baseline_path = checkpoint_path(config, "baseline", architecture)
        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing {baseline_path}; run the train stage first")
        baseline, payload = load_checkpoint(baseline_path, device)
        hardened_path = checkpoint_path(config, "hardened", architecture)
        if hardened_path.exists() and not force:
            print(f"Reusing {hardened_path}; pass --force to retrain")
            hardened, _ = load_checkpoint(hardened_path, device)
        else:
            hardened = build_model(architecture, bundle.num_classes, pretrained=False).to(device)
            hardened.load_state_dict(baseline.state_dict())
            print(
                f"Adversarially training {architecture} at epsilon={config.defense_epsilon:.5f}"
            )
            result = fit_model(
                hardened,
                loaders["train"],
                loaders["val"],
                device,
                config.defense_epochs,
                config.learning_rate,
                config.weight_decay,
                config.patience,
                adversarial_epsilon=config.defense_epsilon,
                adversarial_fraction=config.adversarial_fraction,
            )
            save_checkpoint(
                hardened_path,
                hardened,
                architecture,
                bundle.num_classes,
                bundle.class_names,
                {
                    "kind": "fgsm_adversarial_training",
                    "source_checkpoint": str(baseline_path),
                    "history": result.history,
                    "config": asdict(config),
                },
            )
            write_json(config.output_path / f"history_hardened_{architecture}.json", result.history)
            plot_training_history(
                result.history,
                config.output_path / "figures" / f"training_hardened_{architecture}.png",
            )

        strongest = _strongest_attack(config, architecture)
        if strongest == "jsma":
            # JSMA is valid but far slower; its evaluation signature is still supported.
            print("The measured strongest attack is JSMA; defense showdown may take longer.")
        showdown[architecture] = {"selected_attack": strongest}
        for model_name, model in (("original", baseline), ("hardened", hardened)):
            showdown[architecture][model_name] = {
                "clean": evaluate_clean(
                    model,
                    loaders["test"],
                    device,
                    bundle.num_classes,
                    config.max_eval_batches,
                ),
                "attack": evaluate_attack(
                    model,
                    loaders["test"],
                    device,
                    strongest,
                    config.defense_epsilon,
                    config.pgd_steps,
                    config.pgd_step_size,
                    config.max_eval_batches,
                ),
            }
        del baseline, hardened
    write_json(config.output_path / "showdown_metrics.json", showdown)
    return showdown


def create_forensics(config: ExperimentConfig, device: torch.device) -> list[str]:
    bundle, loaders = prepare(config)
    generated: list[str] = []
    for architecture in config.architectures:
        baseline_path = checkpoint_path(config, "baseline", architecture)
        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing {baseline_path}; run the train stage first")
        baseline, _ = load_checkpoint(baseline_path, device)
        attack_name = _strongest_attack(config, architecture)
        if attack_name not in {"fgsm", "pgd"}:
            attack_name = "pgd"  # plotting helper supports the two dense L-inf attacks
        try:
            clean, truth, adversarial = find_successful_attack(
                baseline,
                loaders["test"],
                device,
                config.defense_epsilon,
                attack_name,
                config.pgd_steps,
                config.pgd_step_size,
            )
        except RuntimeError as error:
            print(f"Skipping forensic plot for {architecture}: {error}")
            continue
        path = config.output_path / "figures" / f"forensic_{architecture}.png"
        forensic_figure(
            baseline,
            target_layer(baseline, architecture),
            clean,
            adversarial,
            truth,
            bundle.class_names,
            path,
            f"{architecture}: clean versus {attack_name.upper()}",
        )
        generated.append(str(path))
        hardened_path = checkpoint_path(config, "hardened", architecture)
        if hardened_path.exists():
            hardened, _ = load_checkpoint(hardened_path, device)
            defense_path = (
                config.output_path / "figures" / f"forensic_defense_{architecture}.png"
            )
            defense_comparison_figure(
                baseline,
                hardened,
                target_layer(baseline, architecture),
                target_layer(hardened, architecture),
                clean,
                adversarial,
                truth,
                bundle.class_names,
                defense_path,
                f"{architecture}: original versus adversarially trained",
            )
            generated.append(str(defense_path))
            del hardened
        del baseline
    write_json(config.output_path / "forensic_manifest.json", generated)
    return generated


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("train", "attack", "defend", "forensics", "report", "all", "smoke")
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--architectures", nargs="+", choices=("resnet34", "mobilenet_v2"), default=None)
    parser.add_argument("--attacks", nargs="+", choices=("fgsm", "pgd", "jsma"), default=["fgsm", "pgd"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--baseline-epochs", type=int, default=12)
    parser.add_argument("--defense-epochs", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--force", action="store_true", help="overwrite model checkpoints")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def make_config(arguments: argparse.Namespace) -> ExperimentConfig:
    config = ExperimentConfig(
        data_dir=arguments.data_dir,
        output_dir=arguments.output_dir,
        batch_size=arguments.batch_size,
        num_workers=arguments.num_workers,
        baseline_epochs=arguments.baseline_epochs,
        defense_epochs=arguments.defense_epochs,
        image_size=arguments.image_size,
        seed=arguments.seed,
        max_eval_batches=arguments.max_eval_batches,
        download=not arguments.no_download,
        pretrained=not arguments.no_pretrained,
    )
    if arguments.architectures:
        config.architectures = arguments.architectures
    if arguments.stage == "smoke":
        config.dataset = "fake"
        config.output_dir = (
            "artifacts_smoke" if arguments.output_dir == "artifacts" else arguments.output_dir
        )
        config.pretrained = False
        config.download = False
        config.image_size = min(arguments.image_size, 64)
        config.batch_size = min(arguments.batch_size, 8)
        config.num_workers = 0
        config.baseline_epochs = 1
        config.defense_epochs = 1
        config.pgd_steps = 2
        config.epsilon_values = [8 / 255]
        config.defense_epsilon = 8 / 255
        config.max_eval_batches = 1
        config.fake_size = 60
    return config


def main() -> None:
    arguments = parse_arguments()
    config = make_config(arguments)
    device = resolve_device(arguments.device)
    print(f"device={device}; dataset={config.dataset}; output={config.output_dir}")
    stage = "all" if arguments.stage == "smoke" else arguments.stage
    if stage in {"train", "all"}:
        train_baselines(config, device, arguments.force)
    if stage in {"attack", "all"}:
        evaluate_attacks(config, device, arguments.attacks)
    if stage in {"defend", "all"}:
        harden_models(config, device, arguments.force)
    if stage in {"forensics", "all"}:
        create_forensics(config, device)
    if stage in {"report", "all"}:
        path = generate_results_report(config.output_dir)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

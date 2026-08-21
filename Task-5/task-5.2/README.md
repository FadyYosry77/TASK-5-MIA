# Task 5.2 — Adversarial robustness and XAI on Caltech-101

This subfolder is a complete, reproducible PyTorch implementation of all five requested phases: transfer learning, adversarial attacks, explainability, forensic analysis, and model hardening. It trains both ResNet-34 and MobileNetV2, implements FGSM, PGD and an efficient maximal untargeted JSMA variant, implements vanilla saliency and Grad-CAM, and evaluates FGSM adversarial training as the defense.

The code keeps images in `[0,1]` and performs ImageNet normalization inside the model. Consequently, `epsilon=8/255` always means eight 8-bit pixel levels; it is not accidentally applied in normalized space.

## Project layout

```text
adv_pipeline/
  attacks.py          FGSM, PGD, maximal untargeted JSMA, norm metrics
  config.py           configuration, device choice, deterministic seeding
  data.py             Caltech-101, augmentation, stratified train/val/test split
  evaluation.py       clean/attacked accuracy, conditional ASR, epsilon sweeps
  explainability.py   vanilla saliency and Grad-CAM
  models.py           ResNet-34/MobileNetV2 transfer-learning setup
  reporting.py        JSON-to-Markdown measured-results generator
  training.py         baseline and adversarial training with early stopping
  visualization.py    curves and complete forensic comparison figures
run_experiment.py     command-line orchestration for all five phases
tests/                focused correctness tests
REPORT.md             formal methodology, analysis guide, and references
```

## Setup

Python 3.10+ is recommended. From the combined repository root, enter this
task directory before running its commands:

```bash
cd task-5.2
python -m pip install -r requirements.txt
pytest -q
```

Caltech-101 and ImageNet pretrained weights download automatically on the first real run. The installed `torchvision` loader excludes the non-object `BACKGROUND_Google` directory, leaving 101 categories. The classifier size is still discovered dynamically rather than hard-coded.

## Run the experiment

Run everything in sequence:

```bash
python run_experiment.py all --data-dir data --output-dir artifacts
```

On a CPU, use separate stages so a run can be resumed. Existing checkpoints are reused unless `--force` is supplied:

```bash
python run_experiment.py train
python run_experiment.py attack --attacks fgsm pgd
python run_experiment.py defend
python run_experiment.py forensics
python run_experiment.py report
```

JSMA is intentionally opt-in for the full sweep because sparse iterative attacks on 224×224×3 inputs are expensive:

```bash
python run_experiment.py attack --attacks fgsm pgd jsma
```

To verify the complete control flow quickly without claiming Caltech-101 results:

```bash
python run_experiment.py smoke
```

This uses `FakeData`, no pretrained weights, one epoch, and writes to `artifacts_smoke/`. Those numbers are software-validation results only.

## Outputs and interpretation

Every run records its resolved configuration, exact split indices, class list, checkpoints, training histories, metrics JSON, figures, and `RESULTS.md`. Attack success rate is conditioned on samples the clean model classified correctly; attacked accuracy uses the complete evaluated test set. This distinction prevents naturally incorrect examples from being counted as successful attacks.

The defense showdown uses the empirically strongest evaluated attack at the epsilon closest to `8/255`, then attacks each original and hardened model white-box. The forensic defense plot additionally sends the exact same baseline-crafted adversarial tensor to both models so changes in attention can be compared fairly.

See [REPORT.md](REPORT.md) for the full investigation protocol, equations, expected comparisons, and limitations.

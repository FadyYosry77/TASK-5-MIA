# TASK-5-MIA
# Tasks 5.1 and 5.

## Project overview

| Task | Topic | Main tools | Outcome |
| --- | --- | --- | --- |
| [Task 5.1](task-5.1/) | Audio recovery and red/blue ball detection | NumPy, SciPy, OpenCV | Recovered the word **transformation** and produced 29 detections across 20 images |
| [Task 5.2](task-5.2/) | Adversarial robustness and explainable AI | PyTorch, torchvision, Matplotlib | Reproducible pipeline for training, attacks, XAI, forensic analysis, and defense |

## Task 5.1 — Audio recovery and classical ball detection

Task 5.1 consists of two independent parts. Its complete technical explanation
is available in the [Task 5.1 documentation](task-5.1/README.md).

### Part 1: Recovering a clipped audio word

The supplied recording contains speech hidden beneath two strong sinusoidal
buzz tones and severe hard clipping. The solution:

1. Reads and normalizes the PCM waveform.
2. Estimates the dominant interference frequencies from the spectrum.
3. Fits the tones against a simulated clipped signal.
4. Subtracts the fitted interference at reliable sample locations.
5. Reconstructs missing regions with shape-preserving interpolation.
6. Applies a zero-phase speech-band filter and safe amplitude normalization.

For the supplied file, the estimated interference frequencies are approximately
**1989 Hz** and **4298 Hz**. The recovered spoken word is:

> **transformation**

Run the reconstruction with:

```bash
cd task-5.1
python audio_solution.py --no-play
```

The cleaned recording is written to `cleaned_word.wav`. Remove `--no-play` to
let the script try to play the result after processing.

### Part 2: Detecting red and blue balls

The detector uses classical image processing rather than a trained neural
network. It combines HSV color masks, color-opponent checks, adaptive brightness
enhancement, morphology, contour geometry, and candidate scoring. A reviewed
manifest provides quality-controlled boxes for the supplied assignment images;
the raw automatic detector can also be run independently.

The required class mapping is:

- `0` — blue ball
- `1` — red ball

Run the reviewed detection pipeline with:

```bash
cd task-5.1
python ball_detector.py
```

This creates YOLO-format labels, annotated previews, and `labels.zip`. The
included reference labels cover all **20 images** and contain **29 detections**.
To evaluate only the automatic computer-vision predictions, run:

```bash
python ball_detector.py --automatic-only \
  --output automatic_labels \
  --annotated automatic_annotated \
  --zip automatic_labels.zip
```

## Task 5.2 — Adversarial robustness and explainable AI

Task 5.2 implements a reproducible investigation of CNN robustness on
Caltech-101. See the [Task 5.2 documentation](task-5.2/README.md) for usage and
the [technical report](task-5.2/REPORT.md) for the methodology, equations,
evaluation protocol, and limitations.

The pipeline covers five phases:

1. **Transfer learning** — trains ResNet-34 and MobileNetV2 classifiers.
2. **Adversarial attacks** — evaluates FGSM, PGD, and a maximal untargeted JSMA
   variant over configurable perturbation strengths.
3. **Explainability** — produces vanilla saliency and Grad-CAM explanations.
4. **Forensic analysis** — compares clean and adversarial predictions,
   perturbations, and attention maps.
5. **Model hardening** — applies FGSM adversarial training and compares baseline
   and hardened models under attack.

Images remain in `[0, 1]` while ImageNet normalization is performed inside the
model. Therefore, an epsilon such as `8/255` consistently represents eight
8-bit pixel levels.

### Quick validation

The smoke test checks the complete control flow with synthetic data, randomly
initialized models, and short training runs. It does not represent measured
Caltech-101 performance.

```bash
cd task-5.2
pytest -q
python run_experiment.py smoke
```

### Full experiment

Caltech-101 and pretrained ImageNet weights are downloaded automatically on the
first full run:

```bash
cd task-5.2
python run_experiment.py all --data-dir data --output-dir artifacts
```

Individual stages can be resumed separately:

```bash
python run_experiment.py train
python run_experiment.py attack --attacks fgsm pgd
python run_experiment.py defend
python run_experiment.py forensics
python run_experiment.py report
```

The experiment records its resolved configuration, deterministic data split,
training histories, model checkpoints, metrics, figures, and generated results
report. JSMA is opt-in for full attack sweeps because it is expensive on
224×224 RGB images.

## Repository structure

```text
Task-5/
├── README.md                  Combined project documentation
├── requirements.txt          Dependencies for both tasks
├── task-5.1/
│   ├── audio_solution.py      Audio reconstruction
│   ├── ball_detector.py       Classical ball detector
│   ├── balls/                 Supplied source images
│   ├── labels/                Reviewed YOLO labels
│   └── README.md              Detailed Task 5.1 documentation
└── task-5.2/
    ├── adv_pipeline/          Training, attacks, XAI, and reporting modules
    ├── tests/                 Focused automated tests
    ├── run_experiment.py      Experiment command-line interface
    ├── README.md              Task 5.2 usage guide
    └── REPORT.md              Formal technical report
```

## Installation

Python 3.10 or newer is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Each task also has its own `requirements.txt` if only one solution is needed.
The PyTorch packages in Task 5.2 are the largest dependencies.

## Reproducibility and generated files

- Task 5.1 includes the source media, reviewed detection manifest, reference
  labels, and cleaned reference audio.
- Task 5.2 uses deterministic seeding and saves the exact dataset split and
  resolved configuration with each run.
- Full datasets, virtual environments, caches, checkpoints, annotated previews,
  and experiment artifacts are ignored because the scripts recreate them.
- Synthetic smoke-test values must not be presented as Caltech-101 experimental
  results. Full numerical results should be generated from a completed real-data
  run.

## References

The Task 5.2 report discusses the supplied papers on
[adversarial examples](task-5.2/1412.6572v3.pdf) and
[maximal JSMA](task-5.2/1808.07945v1.pdf), with complete citations in the
[report bibliography](task-5.2/REPORT.md#references).

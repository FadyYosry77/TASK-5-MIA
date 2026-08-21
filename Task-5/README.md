# Tasks 5.1 and 5.2

This repository combines both Task 5 solutions in one GitHub-ready project.
Each task remains self-contained so its commands, dependencies, and report are
easy to find.

## Contents

- [`task-5.1/`](task-5.1/) — audio recovery and classical red/blue ball
  detection.
- [`task-5.2/`](task-5.2/) — adversarial robustness and explainability on
  Caltech-101.

## Setup

Python 3.10 or newer is recommended. To install everything into one virtual
environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You can instead install the `requirements.txt` inside either task if you only
want to run that task.

## Quick start

Task 5.1:

```bash
cd task-5.1
python audio_solution.py --no-play
python ball_detector.py
```

Task 5.2:

```bash
cd task-5.2
pytest -q
python run_experiment.py smoke
```

See each task's README for its methodology and complete usage instructions.
Downloaded datasets, virtual environments, caches, checkpoints, and generated
experiment artifacts are intentionally excluded from version control and can
be recreated by the supplied scripts.

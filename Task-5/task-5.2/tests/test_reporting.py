import json

from adv_pipeline.reporting import generate_results_report


def test_report_uses_saved_metrics(tmp_path):
    metrics = {
        "resnet34": {
            "accuracy": 0.5,
            "top5_accuracy": 0.8,
            "macro_accuracy": 0.4,
        }
    }
    (tmp_path / "baseline_metrics.json").write_text(json.dumps(metrics))
    output = generate_results_report(tmp_path)
    text = output.read_text()
    assert "50.00%" in text
    assert "resnet34" in text

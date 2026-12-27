"""Evaluate the official Arm NSS test sequence with Model Gym metrics."""

import json
from math import isnan
from pathlib import Path

from huggingface_hub import hf_hub_download
from ng_model_gym.core.evaluator.metrics import get_metrics

from tianyi.models.arm_nss.infer import CONFIG, load_config, restore_frames, write_frame


def score(output, *, device="cuda"):
    weights = hf_hub_download(
        "Arm/neural-graphics-dataset",
        "nss/test/test_full_resolution_sample.safetensors",
        repo_type="dataset",
        revision="927bc07a1ad28f2a59c3d957d6b2f9e0f036fadb",
    )
    test_dir = Path(weights).parent
    params = load_config(CONFIG, test_dir)
    metrics = [metric.to(device) for metric in get_metrics(params, mode="test")]
    history = {str(metric): {} for metric in metrics}
    predictions = output / "predicted"
    predictions.mkdir(parents=True, exist_ok=True)
    for index, (prediction, target, sequence) in enumerate(
        restore_frames(params, device=device)
    ):
        for metric in metrics:
            if metric.is_streaming:
                metric.update(prediction, target, seq_id=sequence)
            else:
                metric.update(prediction, target)
            value = metric.compute().item()
            history[str(metric)][str(index)] = None if isnan(value) else value
        write_frame(predictions, index, prediction)
    if any(len(row) != 100 for row in history.values()):
        raise ValueError("Expected all 100 frames of the official NSS test sequence")
    (output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))

"""Evaluate WaLa-SV-1B on five Google Scanned Objects using Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_wala", "/opt/tianyi/wala", "-m", "evaluation.gso_wala.evaluate"
    )

"""Evaluate ScoreSDE VE Shapes3D on MetaX C500 with Inception Score."""

from evaluation.inception_score.evaluate import MODEL, ROOT, evaluate

if __name__ == "__main__":
    evaluate(
        ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh",
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.inception_score._score",
            "--device",
            "cpu",
        ],
    )

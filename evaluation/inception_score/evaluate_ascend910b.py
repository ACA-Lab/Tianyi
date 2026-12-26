from evaluation.inception_score.evaluate import MODEL, ROOT, evaluate

if __name__ == "__main__":
    evaluate(
        ROOT / "tianyi/platforms/Ascend_910B" / MODEL / "run.sh",
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.inception_score._score",
            "--device",
            "cpu",
        ],
    )

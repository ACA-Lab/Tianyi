"""Evaluate single-view reconstruction on HY3D-Bench with Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "hy3d_test_object",
        ("michelangelo",),
        "hy3d",
        python_paths={"michelangelo": "/opt/tianyi/michelangelo:/opt/lightning19"},
    )

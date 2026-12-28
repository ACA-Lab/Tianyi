"""Measure the Chamfer distance for TRELLIS.2-4B on GSO tableware."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_ovoxel",
        "/opt/tianyi/trellis2",
        "-c",
        "from evaluation.gso_ovoxel.score import main; "
        "from tianyi.platforms.Ascend_910B.trellis2_4b.infer import run; run(main)",
        "--model",
        "trellis2_4b",
    )

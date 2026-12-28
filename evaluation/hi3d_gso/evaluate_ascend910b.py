"""Evaluate the five Hi3D orbits on Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "hi3d-gso-ascend910b",
        "/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:/opt/sd15:/opt/lightning19:/opt/tianyi/one2345/deps",
        "-c",
        "from evaluation.hi3d_gso.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.hi3d.infer import run; run(main)",
    )

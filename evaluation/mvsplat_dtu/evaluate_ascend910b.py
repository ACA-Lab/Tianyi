"""Render and score the 25 DTU target views with MVSplat on Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "mvsplat_dtu",
        "/opt/tianyi/mvsplat",
        "-c",
        "from evaluation.mvsplat_dtu.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.mvsplat.infer import render; main(render)",
    )

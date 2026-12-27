"""Evaluate the indexed RealEstate10K views on Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "re10k_subset",
        "/opt/tianyi/pixelsplat",
        "-c",
        "from evaluation.re10k_subset.score import main; "
        "from tianyi.platforms.Ascend_910B.pixelsplat.infer import render; main(render)",
        "--model",
        "pixelsplat",
    )

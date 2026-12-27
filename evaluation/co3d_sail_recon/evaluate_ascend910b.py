"""Evaluate SAIL-Recon on the eight-view CO3D split."""

from evaluation.co3d_pose.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "sail_recon",
        ["--scenes", "/outputs/images", "--output", "/outputs/predictions"],
        score_args=[
            "--predictions",
            "/outputs/predictions",
            "--ground-truth",
            "/outputs/ground_truth",
            "--output",
            "/outputs/metrics.json",
        ],
    )

"""Evaluate AnySplat on the four-view CO3D split."""

from evaluation.co3d_pose.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "anysplat",
        ["--requests", "/outputs/requests.jsonl"],
        score_path="/opt/tianyi/anysplat:/opt/tianyi/zipmo:/opt/tianyi/da3",
    )

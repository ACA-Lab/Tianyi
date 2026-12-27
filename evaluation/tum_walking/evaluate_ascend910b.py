"""Measure trajectory error on TUM walking_xyz with Human3R."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "tum_walking",
        ["human3r"],
        "tum-walking",
        python_paths={
            "human3r": "/opt/tianyi/human3r/dinov2:/opt/tianyi/human3r/src:/opt/tianyi/human3r:/opt/tianyi/da3"
        },
    )

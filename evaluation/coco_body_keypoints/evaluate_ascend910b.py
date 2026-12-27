"""Evaluate OpenPose BODY_18 on the 100-image COCO val2017 subset."""

from evaluation.coco_body_keypoints.evaluate import ROOT, evaluate


def main():
    evaluate(
        [ROOT / "scripts/run_ascend910b.sh"],
        ROOT / "tianyi/platforms/Ascend_910B/annotators_openpose/run.sh",
        "annotators_openpose_ascend910b",
        TIANYI_ASCEND_PYTHONPATH="/opt/tianyi/coco-keypoints:/opt/wan:/opt/tianyi/wam",
    )


if __name__ == "__main__":
    main()

"""Evaluate OpenPose BODY_18 on the 100-image COCO val2017 subset."""

from evaluation.coco_body_keypoints.evaluate import ROOT, evaluate


def main():
    evaluate(
        [ROOT / "scripts/run_muxic500.sh", "--cpu"],
        ROOT / "tianyi/platforms/MUXI_C500/annotators_openpose/run.sh",
        "annotators_openpose_muxic500",
        TIANYI_MUXI_PYTHONPATH="/opt/tianyi/coco-keypoints",
    )


if __name__ == "__main__":
    main()

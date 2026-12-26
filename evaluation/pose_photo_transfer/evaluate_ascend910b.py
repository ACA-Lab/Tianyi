"""Evaluate paired identity and pose photographs with the frozen 50-item protocol."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        ascend=True,
        judge_451=("anypose",),
        benchmark="pose_photo_transfer",
        settings="pose.json",
    )

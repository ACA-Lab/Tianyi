"""Evaluate AnyPose on the 50 portrait and pose pairs on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("anypose",),
        benchmark="pose_photo_transfer",
        settings="pose.json",
        judge_device_map="auto",
        judge_pythonpaths={
            "anypose": "/opt/tianyi/pyramid-sd3:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
    )

"""Evaluate Klein RefControl on the 50 skeleton and portrait pairs on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/pose-skeleton:/opt/tianyi/torch-2.6-cpu:"
        "/opt/tianyi/pillow-12.3:/opt/tianyi/fashn-vton/deps:/opt/tianyi/davis-pose/deps"
    )
    main(
        models=("klein_refcontrol_pose",),
        benchmark="pose_skeleton_transfer",
        judge_device_map="auto",
        judge_pythonpaths={
            "klein_refcontrol_pose": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
    )

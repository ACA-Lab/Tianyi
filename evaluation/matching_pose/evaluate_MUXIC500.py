"""Evaluate the frozen MatchingPose image pairs on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("nhathoang_klein_9b_matching_pose", "leon_klein_9b_matching_pose"),
        benchmark="matching_pose",
        settings="matching_pose.json",
        judge_pythonpaths={
            "nhathoang_klein_9b_matching_pose": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "leon_klein_9b_matching_pose": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
        },
    )

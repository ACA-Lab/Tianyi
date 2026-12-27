"""Evaluate 50 mannequin-guided synthetic portrait edits."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="matching_pose", settings="matching_pose.json", ascend=True)

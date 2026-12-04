"""Score Klein RefControl on 50 skeleton-guided portrait edits."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="pose_skeleton_transfer",
        dataset_profile="a100-cu124-skeleton-transfer",
    )

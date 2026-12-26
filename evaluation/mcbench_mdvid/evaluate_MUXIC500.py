"""Run MotionPro's MC-Bench MD-Vid evaluation on MetaX C500."""

from evaluation.mcbench_mdvid.evaluate import main

if __name__ == "__main__":
    main(reuse_a100_augmentation=True)

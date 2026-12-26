"""Run the COCO condition benchmark on Ascend 910B."""

from evaluation.coco_control.evaluate import main

if __name__ == "__main__":
    main(ascend=True)

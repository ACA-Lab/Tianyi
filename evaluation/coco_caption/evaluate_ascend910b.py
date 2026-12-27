"""Caption and score the COCO subset on Ascend 910B."""

from evaluation.coco_caption.evaluate import main

if __name__ == "__main__":
    main(ascend=True)

"""Score Finegrain placements on Ascend 910B with ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="finegrain_placement",
        ascend=True,
        judge_451={"finegrain_product_placement"},
    )

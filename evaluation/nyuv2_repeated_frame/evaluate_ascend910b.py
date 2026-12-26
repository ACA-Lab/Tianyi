"""Measure depth AbsRel using NYUv2 frame 000001 for both views on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "nyuv2_repeated_frame",
        ["monst3r"],
        "nyuv2-repeated-frame",
        python_paths={"monst3r": "/opt/tianyi/monst3r:/opt/tianyi/da3"},
    )

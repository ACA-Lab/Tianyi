"""Measure reference depth AbsRel on eight 7-Scenes Chess views on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "seven_scenes_reference",
        ["mv_dust3r"],
        "seven-scenes-reference",
        python_paths={"mv_dust3r": "/opt/tianyi/mv-dust3r:/opt/tianyi/da3"},
    )

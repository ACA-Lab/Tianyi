"""Measure AUC@30° over 50 CO3D scenes on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "co3d_fast3r",
        ["fast3r"],
        "co3d-fast3r",
        python_paths={"fast3r": "/opt/tianyi/fast3r:/opt/tianyi/da3:/opt/parquet19"},
    )

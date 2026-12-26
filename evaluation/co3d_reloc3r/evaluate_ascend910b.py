"""Measure AUC@20° over the first 25 CO3D scenes on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "co3d_reloc3r",
        ["reloc3r_512"],
        "co3d-reloc3r",
        python_paths={
            "reloc3r_512": "/opt/tianyi/reloc3r:/opt/tianyi/da3:/opt/parquet19"
        },
    )

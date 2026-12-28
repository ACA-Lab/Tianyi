"""Compare Terra-4M heightmaps on Ascend 910B with the USGS 3DEP references."""

from evaluation.ascend910b import evaluate_kid

if __name__ == "__main__":
    evaluate_kid(
        "terra_4m", "usgs_terrain", python_path="/opt/tianyi/terra", device="cpu"
    )

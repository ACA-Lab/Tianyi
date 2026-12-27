"""Score both stages of HY3D-Bench mesh refinement on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "hy3d_mesh_refinement",
        ("ultrashape",),
        "hy3d-mesh-refinement",
        python_paths={
            "ultrashape": "/opt/tianyi/ultrashape:/opt/sd1:/opt/wan:/workspace"
        },
    )

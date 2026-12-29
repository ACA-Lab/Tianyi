"""Evaluate Hunyuan3D-Omni with the reference mesh's bounding box."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "hy3d_omni_bbox",
        ("hunyuan3d_omni",),
        "hy3d",
        python_paths={
            "hunyuan3d_omni": "/opt/tianyi/hunyuan3d-omni:/opt/tianyi/ultrashape:/opt/sd1",
        },
    )

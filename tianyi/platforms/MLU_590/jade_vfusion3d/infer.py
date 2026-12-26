"""Reconstruct an OBJ mesh with Jade Choghari's VFusion3D on MLU590."""

from pathlib import Path

from tianyi.models.vfusion3d.infer import main
from tianyi.platforms.MLU_590.vfusion3d.infer import export_mesh as export_mesh
from tianyi.platforms.MLU_590.vfusion3d.infer import load_model as load_model

if __name__ == "__main__":
    main(
        Path(__file__).resolve().parents[3] / "models/jade_vfusion3d/config.json",
        load=load_model,
    )

"""Reconstruct an OBJ mesh with VFusion3D on MLU590."""

from pathlib import Path

from tianyi.models.vfusion3d.infer import export_mesh as export_mesh
from tianyi.models.vfusion3d.infer import load_model as load_generator
from tianyi.models.vfusion3d.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    return load_generator(config, device="mlu:0")


if __name__ == "__main__":
    main(
        Path(__file__).resolve().parents[3] / "models/vfusion3d/config.json",
        load=load_model,
    )

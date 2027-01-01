"""Generate an OBJ mesh with Jade Choghari's VFusion3D checkpoint."""

from pathlib import Path

from tianyi.models.vfusion3d.infer import export_mesh as export_mesh
from tianyi.models.vfusion3d.infer import load_model as load_model
from tianyi.models.vfusion3d.infer import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))

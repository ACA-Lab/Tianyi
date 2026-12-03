"""Generate an OBJ mesh with Jade Choghari's VFusion3D checkpoint."""

from pathlib import Path

from tianyi.models.vfusion3d.infer import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))

"""Generate a colored mesh with Jade Choghari's VFusion3D checkpoint."""

from pathlib import Path

from tianyi.models.jade_vfusion3d import infer as reference

if __name__ == "__main__":
    reference.main(Path(reference.__file__).with_name("config.json"))

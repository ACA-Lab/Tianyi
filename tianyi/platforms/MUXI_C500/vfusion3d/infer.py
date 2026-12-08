"""Reconstruct a colored 3D mesh from one RGB image on MetaX C500."""

from pathlib import Path

from tianyi.models.vfusion3d import infer as reference

if __name__ == "__main__":
    reference.main(Path(reference.__file__).with_name("config.json"))

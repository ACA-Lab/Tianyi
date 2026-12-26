"""Generate a TRELLIS.2-4B O-Voxel mesh on MetaX C500."""

import os

from tianyi.models.trellis2_4b.infer import main


def configure():
    os.environ["SPARSE_CONV_BACKEND"] = "puretorch"


if __name__ == "__main__":
    configure()
    main()

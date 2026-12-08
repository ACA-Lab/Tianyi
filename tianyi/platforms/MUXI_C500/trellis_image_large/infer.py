"""Reconstruct a mesh from a foreground RGBA image on MetaX C500."""

from tianyi.models.trellis_image_large.infer import main
from tianyi.models.trellis_image_large.infer import reconstruct as reconstruct

if __name__ == "__main__":
    main(description=__doc__)

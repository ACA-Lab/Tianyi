"""Reconstruct a mesh from a foreground RGBA image with ManiFold on MetaX C500."""

from tianyi.models.manifold.infer import CONFIG, main
from tianyi.models.manifold.infer import reconstruct as reconstruct

if __name__ == "__main__":
    main(CONFIG, __doc__)

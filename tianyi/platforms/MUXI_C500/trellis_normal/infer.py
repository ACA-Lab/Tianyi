"""Reconstruct a mesh from an RGBA normal map on MetaX C500."""

from tianyi.models.trellis_normal.infer import CONFIG, STEPS, main
from tianyi.models.trellis_normal.infer import reconstruct as reconstruct

if __name__ == "__main__":
    main(CONFIG, __doc__, default_steps=STEPS)

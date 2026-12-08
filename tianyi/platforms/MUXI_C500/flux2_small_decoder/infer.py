"""Reconstruct an RGB image with the FLUX.2 small decoder on MetaX C500."""

from tianyi.models.flux2_small_decoder.infer import load_model, reconstruct
from tianyi.models.sr_cli import main

if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)

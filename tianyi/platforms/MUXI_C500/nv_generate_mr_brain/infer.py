"""Generate synthetic T1 brain volumes with NV-Generate-MR-Brain on MetaX C500."""

from tianyi.models.nv_generate_mr_brain.infer import AUTOENCODER, DENOISER, main

if __name__ == "__main__":
    main(__doc__, "mr-brain", DENOISER, AUTOENCODER)

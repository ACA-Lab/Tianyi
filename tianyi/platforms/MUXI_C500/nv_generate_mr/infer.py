"""Generate synthetic T1 MRI volumes with NV-Generate-MR on MetaX C500."""

from tianyi.models.nv_generate_mr.infer import AUTOENCODER, DENOISER, main

if __name__ == "__main__":
    main(__doc__, "mr", DENOISER, AUTOENCODER)

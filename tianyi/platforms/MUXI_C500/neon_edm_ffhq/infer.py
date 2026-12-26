"""Generate 64 × 64 FFHQ images with Neon EDM on MetaX C500."""

from tianyi.models.neon_edm_ffhq.infer import main

if __name__ == "__main__":
    main(torchrun=False)

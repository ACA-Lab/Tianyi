"""Reconstruct nine video frames with PrunaVAED on MetaX C500."""

from tianyi.models.prunavaed.infer import SIZE, load_model, reconstruct
from tianyi.models.video_vae import main

if __name__ == "__main__":
    main(load_model, reconstruct, SIZE)

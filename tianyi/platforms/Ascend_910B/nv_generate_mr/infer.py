"""Generate T1-weighted MRI volumes on Ascend 910B."""

from tianyi.models.nv_generate_mr.infer import AUTOENCODER, DENOISER
from tianyi.platforms.Ascend_910B.nv_generate_volume import generate

if __name__ == "__main__":
    generate(__doc__, "mr", DENOISER, AUTOENCODER)

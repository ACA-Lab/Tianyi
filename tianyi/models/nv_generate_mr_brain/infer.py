"""Generate T1-weighted brain MRI volumes with NVIDIA NV-Generate-MR-Brain."""

from tianyi.models.nv_generate_volume import main

DENOISER = {
    "repo_id": "nvidia/NV-Generate-MR-Brain",
    "filename": "models/diff_unet_3d_rflow-mr-brain_v1.pt",
    "revision": "ef9759bf221265b2704569cdeeac20bbf03b62ee",
}
AUTOENCODER = {
    "repo_id": "nvidia/NV-Generate-CT",
    "filename": "models/autoencoder_v1.pt",
    "revision": "430f2c82a96dce44b455de5876d43a5a9f753cb2",
}


if __name__ == "__main__":
    main(__doc__, "mr-brain", DENOISER, AUTOENCODER)

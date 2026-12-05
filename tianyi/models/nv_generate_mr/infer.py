"""Generate T1-weighted MRI volumes with NVIDIA NV-Generate-MR."""

from tianyi.models.nv_generate_volume import main

DENOISER = {
    "repo_id": "nvidia/NV-Generate-MR",
    "filename": "models/diff_unet_3d_rflow-mr.pt",
    "revision": "47a4af30645063be184a322a24ed872c26a9b57f",
}
AUTOENCODER = {
    "repo_id": "nvidia/NV-Generate-MR",
    "filename": "models/autoencoder_v2.pt",
    "revision": "47a4af30645063be184a322a24ed872c26a9b57f",
}


if __name__ == "__main__":
    main(__doc__, "mr", DENOISER, AUTOENCODER)

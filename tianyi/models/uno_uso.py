"""Resolve the original FLUX, T5 and CLIP weights for UNO and USO."""

import os

from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files

FLUX = {
    "repo_id": "AI-ModelScope/FLUX.1-dev",
    "revision": "a23b462e3c4e0923fa80e4a077d0f60c42825316",
    "files": {
        "flux1-dev.safetensors": "4610115bb0c89560703c892c59ac2742fa821e60ef5871b33493ba544683abd7",
        "ae.safetensors": "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
    },
}
T5 = {
    "repo_id": "google/t5-v1_1-xxl",
    "revision": "3db67ab1af984cf10548a73467f0e5bca2aaaeb2",
    "allow_patterns": ["*.json", "spiece.model", "pytorch_model.bin"],
}
CLIP = {
    "repo_id": "openai/clip-vit-large-patch14",
    "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "allow_patterns": ["*.json", "merges.txt", "model.safetensors"],
}


def set_checkpoint_paths(lora):
    # The author modules read the checkpoint paths during import.
    base = download_files(**FLUX)
    os.environ.update(
        FLUX_DEV=str(base / "flux1-dev.safetensors"),
        AE=str(base / "ae.safetensors"),
        T5=snapshot_download(**T5),
        CLIP=snapshot_download(**CLIP),
        LORA=str(lora),
    )

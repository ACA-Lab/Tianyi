"""Generate images with the Q4_K_M FLUX.1 Krea checkpoint on MLU590."""

from tianyi.platforms.MLU_590.comfy_quantstack import run

VAE = {
    "folder": "vae",
    "repo_id": "AI-ModelScope/FLUX.1-dev",
    "modelscope_revision": "a23b462e3c4e0923fa80e4a077d0f60c42825316",
    "filename": "ae.safetensors",
    "sha256": "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
}

if __name__ == "__main__":
    run(
        "quantstack_flux_1_krea_q4_k_m",
        __doc__,
        seed_node="7",
        save_node="9",
        vae_source=VAE,
    )

"""Generate images with lllyasviel FLUX.1 Dev Q4_K_S on MLU590."""

from tianyi.platforms.MLU_590.comfy_flux_gguf import run

if __name__ == "__main__":
    run(
        "lllyasviel_flux_dev_q4_k_s",
        __doc__,
        seed_node="9",
        save_node="11",
        reserve_vram=6,
    )

"""Edit a reference image with the Unsloth FLUX.2 Klein GGUF on MLU590."""

from tianyi.platforms.MLU_590.comfy_flux2_edit import run

if __name__ == "__main__":
    run(
        "unsloth_flux2_klein_base_9b_gguf",
        __doc__,
        prompt_node="92:113",
        seed_node="92:105",
        save_node="94",
        gguf=True,
    )

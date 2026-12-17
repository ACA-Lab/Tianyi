"""Edit a reference image with FLUX.2 Klein 9B FP8 on MLU590."""

from tianyi.platforms.MLU_590.comfy_flux2_edit import run

if __name__ == "__main__":
    run(
        "flux2_klein_9b_fp8_edit",
        __doc__,
        prompt_node="74",
        seed_node="73",
        save_node="9",
    )

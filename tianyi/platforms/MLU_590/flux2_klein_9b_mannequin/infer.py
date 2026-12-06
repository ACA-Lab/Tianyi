"""Apply the FLUX.2 Klein 9B Mannequin adapter on MLU590."""

from tianyi.platforms.MLU_590.comfy_flux2_edit import run

if __name__ == "__main__":
    run(
        "flux2_klein_9b_mannequin",
        __doc__,
        prompt_node="75:74",
        seed_node="75:73",
        save_node="9",
    )

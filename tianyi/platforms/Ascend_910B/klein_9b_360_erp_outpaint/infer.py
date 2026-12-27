"""Outpaint a 360° panorama with FLUX.2 Klein Base 9B on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_klein import main
from tianyi.platforms.Ascend_910B.comfy_quantization import install_writeback


def panorama(erp_image, coverage, state_json, **kwargs):
    # With no shots or stickers, PanoramaCutout returns the full canvas.
    if coverage != "360" or state_json:
        raise ValueError("Expected a full panorama with an empty cutout state")
    return (erp_image.float().cpu().clamp(0, 1),)


def setup(work, config, graph):
    install_writeback()
    return {"PanoramaCutout": panorama}


if __name__ == "__main__":
    main(
        "klein_9b_360_erp_outpaint",
        image_node="69",
        prompt_node="6",
        seed_node="31",
        seed_field="seed",
        save_node="66",
        copy_input=True,
        setup=setup,
    )

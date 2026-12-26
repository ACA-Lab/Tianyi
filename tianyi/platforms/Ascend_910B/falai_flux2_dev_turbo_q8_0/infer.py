"""Generate images with FALAI FLUX.2-dev Turbo Q8_0 on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_klein import main


def gguf_nodes(work, config, graph):
    from gguf_nodes.nodes import UnetLoaderGGUF

    return {"UnetLoaderGGUF": UnetLoaderGGUF().load_unet}


if __name__ == "__main__":
    main(
        "falai_flux2_dev_turbo_q8_0", prompt_node="6", seed_node="25", setup=gguf_nodes
    )

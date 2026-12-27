"""Restore the audio and video connectors omitted from the Q8_0 transformer."""

from unittest.mock import patch

from tianyi.platforms.Ascend_910B.comfy_ltx import main
from tianyi.platforms.Ascend_910B.ltx_gguf import sampler


def load_transformer(unet_name, connector_name):
    import nodes
    from gguf_nodes.nodes import UnetLoaderGGUF

    from tianyi.models.ltx_gguf_nodes.connectors import LTX2GGUFWithConnectors

    with patch.dict(nodes.NODE_CLASS_MAPPINGS, UnetLoaderGGUF=UnetLoaderGGUF):
        return LTX2GGUFWithConnectors().load(unet_name, connector_name)


if __name__ == "__main__":
    main(
        "quantstack_ltx2_dev_q8",
        prompt_node="4",
        handlers={
            "LTX2GGUFWithConnectors": load_transformer,
            "SamplerCustomAdvanced": sampler(reuse_weights=False),
        },
    )

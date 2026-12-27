from functools import partial

from tianyi.platforms.Ascend_910B.comfy_flux import (
    load_components,
    render_with_rms_norm,
)
from tianyi.platforms.Ascend_910B.comfy_sd import main


def load_model(graph):
    import nodes

    model = nodes.UNETLoader().load_unet(**graph["1"]["inputs"])[0]
    return load_components(graph, model)


if __name__ == "__main__":
    main("pixelwave_flux_dev_03", partial(render_with_rms_norm, loader=load_model))

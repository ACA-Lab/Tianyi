"""Upscale 17 RGB frames with the LTX-2.3 ×2 or ×4 adapter."""

import json
from pathlib import Path

from tianyi.models.ltx23_pixel_upscaler.infer import MODEL, main
from tianyi.platforms.Ascend_910B import comfy_ltx


def prepare_guide(folder, graph, request):
    graph["24"]["inputs"]["folder"] = str(Path(request["guides"]).resolve())


def load_guide(folder, width, height):
    from tianyi.models.ltx23_pixel_upscaler.comfy_nodes.davis_guide import (
        DavisUpscaleGuide,
    )

    return DavisUpscaleGuide().load(folder, width, height)


def upscale(requests, scale):
    def workflow(config):
        variant = config["variants"][f"x{scale}"]
        config["models"].append(variant["adapter"])
        graph = json.loads((MODEL / "workflow.json").read_text())
        graph["3"]["inputs"]["lora_name"] = variant["adapter"]["filename"]
        for node, key in (("8", "output_size"), ("24", "input_size")):
            width, height = variant[key]
            graph[node]["inputs"].update(width=width, height=height)
        for request in requests:
            request.setdefault("prompt", config["prompt_template"].format(scale=scale))
        return config, graph

    comfy_ltx.main(
        MODEL.name,
        requests=requests,
        load_workflow=workflow,
        prepare_input=prepare_guide,
        handlers={"DavisUpscaleGuide": load_guide},
        native_noise=True,
    )


if __name__ == "__main__":
    main(upscale_frames=upscale)

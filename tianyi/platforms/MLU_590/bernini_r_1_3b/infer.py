"""Generate Bernini-R 1.3B videos on MLU590."""

import asyncio
import gc
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import prepare_workspace
from tianyi.models.ltxv_webp import encode_webp
from tianyi.models.video_diffusion import read_requests

MODEL = Path(__file__).resolve().parents[3] / "models/bernini_r_1_3b"
RUNTIME = Path("/opt/tianyi/bernini-r")


async def load_nodes(work, config):
    import comfy.options

    argv = sys.argv
    sys.argv = [
        argv[0],
        "--use-pytorch-cross-attention",
        "--preview-method",
        "none",
        *config["server_args"],
    ]
    try:
        comfy.options.enable_args_parsing()
        import folder_paths
        import nodes
    finally:
        sys.argv = argv

    folder_paths.set_input_directory(str(work / "input"))
    folder_paths.set_output_directory(str(work / "output"))
    folder_paths.set_temp_directory(str(work / "temp"))
    folder_paths.set_user_directory(str(work / "user"))
    for folder in {spec["folder"] for spec in config["models"]}:
        folder_paths.add_model_folder_path(folder, str(work / "models" / folder))

    for path in (
        RUNTIME / "comfy/comfy_extras/nodes_custom_sampler.py",
        RUNTIME / "comfy/comfy_extras/nodes_images.py",
        RUNTIME / "comfy/comfy_extras/nodes_hunyuan.py",
        RUNTIME / "nodes/ComfyUI-GGUF",
        RUNTIME / "nodes/ComfyUI-BerniniR",
    ):
        parent = "comfy_extras" if path.suffix == ".py" else "custom_nodes"
        if not await nodes.load_custom_node(str(path), module_parent=parent):
            raise RuntimeError(f"Could not load ComfyUI nodes from {path}")
    return nodes.NODE_CLASS_MAPPINGS


def render(graph, classes):
    from comfy_api.latest import io
    from comfy_api.latest._io import HiddenHolder

    outputs = {}

    def execute(key):
        if key in outputs:
            return outputs[key]
        node = graph[key]
        cls = classes[node["class_type"]]
        inputs = {
            name: execute(value[0])[value[1]] if isinstance(value, list) else value
            for name, value in node["inputs"].items()
        }
        if issubclass(cls, io.ComfyNode):
            cls = cls.PREPARE_CLASS_CLONE(None)
            if key == "13":
                cls.hidden = HiddenHolder.from_dict(
                    {"PROMPT": graph, "EXTRA_PNGINFO": {}}
                )
            outputs[key] = cls.execute(**inputs)
        else:
            outputs[key] = getattr(cls(), cls.FUNCTION)(**inputs)
        return outputs[key]

    return execute("13").ui.as_dict()["images"][0]


def main():
    requests = read_requests(__doc__)

    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["2"]["inputs"].pop("device")
    graph["8"]["inputs"].pop("control_after_generate")
    with TemporaryDirectory(prefix="bernini-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        classes = asyncio.run(load_nodes(work, config))
        set_precision()
        for index, request in enumerate(requests):
            graph["4"]["inputs"]["text"] = request["prompt"]
            graph["8"]["inputs"]["noise_seed"] = request["seed"]
            graph["13"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
            with torch.inference_mode():
                saved = render(graph, classes)
            webp = work / "output" / saved["subfolder"] / saved["filename"]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            encode_webp([webp], output, fps=graph["13"]["inputs"]["fps"])
            webp.unlink()
            gc.collect()
            torch.mlu.empty_cache()


if __name__ == "__main__":
    main()

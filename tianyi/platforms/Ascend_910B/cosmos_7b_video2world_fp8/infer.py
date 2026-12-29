"""Animate an image with Cosmos 7B Video2World FP8 on Ascend 910B."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import prepare_workspace
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import configure
from tianyi.platforms.Ascend_910B.comfy_wan import save_animation, save_video


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models" / "cosmos_7b_video2world_fp8"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    configure(config["server_args"])
    import folder_paths
    import nodes
    from comfy_extras.nodes_cosmos import CosmosImageToVideoLatent

    install()
    classes = {
        **nodes.NODE_CLASS_MAPPINGS,
        "CosmosImageToVideoLatent": CosmosImageToVideoLatent,
    }
    with TemporaryDirectory() as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        folder_paths.set_input_directory(str(work / "input"))
        folder_paths.set_output_directory(str(work / "output"))
        for folder in (work / "models").iterdir():
            folder_paths.add_model_folder_path(
                folder.name, str(folder), is_default=True
            )

        models = {}
        for i, row in enumerate(requests):
            name = f"input-{i:03d}.png"
            with Image.open(row["image"]) as image:
                image.convert("RGB").save(work / "input" / name)
            graph["84"]["inputs"]["image"] = name
            graph["42"]["inputs"]["text"] = row["prompt"]
            graph["3"]["inputs"]["seed"] = row["seed"]
            frames = render_frames(graph, classes.__getitem__, models, save_node="69")
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            save_animation(
                frames, graph["69"]["inputs"], work / "output", save_video, target
            )


if __name__ == "__main__":
    main()

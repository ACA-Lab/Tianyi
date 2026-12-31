"""Generate a video with HuMo's image-only conditioning on Ascend 910B."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import (
    render_video,
    start_image,
    wan_workspace,
)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models/wan21_humo_17b_q4_k_s"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with wan_workspace(config):
        from tianyi.models.wan21_humo_17b_q4_k_s.custom_nodes import (
            HuMoImageOnlyConditioning,
        )

        models = {}
        handlers = {"HuMoImageOnlyConditioning": HuMoImageOnlyConditioning().execute}
        for row in requests:
            start_image(row, graph, models)
            graph["5"]["inputs"]["text"] = row["prompt"]
            graph["11"]["inputs"]["noise_seed"] = row["seed"]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            render_video(
                graph, models, "14", target, cache_keys=("6", "8"), handlers=handlers
            )


if __name__ == "__main__":
    main()

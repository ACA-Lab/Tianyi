"""Generate image-conditioned video with LingBot World's NF4 experts."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from tianyi.models.video_diffusion import read_requests, write_video


def load_pipeline(checkpoint):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(**checkpoint))
    spec = spec_from_file_location("generate_prequant", root / "generate_prequant.py")
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    return source.WanI2V_PreQuant(checkpoint_dir=str(root), t5_cpu=True)


def main(pipeline_loader=load_pipeline):
    requests = read_requests(__doc__, image_conditioned=True)
    import torch
    from PIL import Image

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipeline = pipeline_loader(config["checkpoint"])
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        video = pipeline.generate(
            input_prompt=request["prompt"],
            img=image,
            seed=request["seed"],
            **config["sampling"],
        )
        if not torch.isfinite(video).all():
            raise ValueError(f"Non-finite video pixels for {request['output']}")
        pixels = ((video + 1) / 2 * 255).clamp(0, 255).byte()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(pixels.permute(1, 2, 3, 0).cpu().numpy(), output, config["fps"])


if __name__ == "__main__":
    main()

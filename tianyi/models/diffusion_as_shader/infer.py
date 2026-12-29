"""Generate a video from an image and prompt using MoGe tracking."""

import json
from multiprocessing import get_context
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def generate(request, checkpoint, geometry, sampling):
    import torch
    from diffusers.utils import load_image
    from models.pipelines import CameraMotionGenerator, DiffusionAsShaderPipeline
    from moge.model.v1 import MoGeModel

    output = Path(request["output"])
    renderer = DiffusionAsShaderPipeline(output_dir=str(output.parent))
    image = renderer.transform(load_image(str(request["image"])))
    moge = MoGeModel.from_pretrained(geometry).to(renderer.device)
    scene = moge.infer(image.to(renderer.device))

    frames = sampling["frames"]
    height, width = scene["points"].shape[:2]
    points = scene["points"].reshape(1, height * width, 3).repeat(frames, 1, 1)
    camera = CameraMotionGenerator(None, frame_num=frames, device=renderer.device)
    camera.set_intr(scene["intrinsics"])
    poses = torch.eye(4).unsqueeze(0).repeat(frames, 1, 1)
    projected = camera.w2s_moge(points, poses).reshape(frames, height, width, 3)
    _, tracking = renderer.visualize_tracking_moge(
        projected.cpu().numpy(), scene["mask"].cpu().numpy(), save_tracking=False
    )
    renderer._infer(
        prompt=request["prompt"],
        model_path=checkpoint,
        tracking_tensor=tracking,
        image_tensor=image,
        output_path=str(output.resolve()),
        num_inference_steps=sampling["steps"],
        guidance_scale=sampling["guidance_scale"],
        fps=sampling["fps"],
        seed=request["seed"],
    )


def main(generate_video=generate):
    requests = read_requests(__doc__, image_conditioned=True)
    from huggingface_hub import hf_hub_download, snapshot_download

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    geometry = hf_hub_download(**config["geometry"])
    # Reusing the renderer changes the tracking samples across requests.
    context = get_context("spawn")
    for request in requests:
        process = context.Process(
            target=generate_video,
            args=(request, checkpoint, geometry, config["sampling"]),
        )
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(f"Generation failed for {request['output']}")


if __name__ == "__main__":
    main()

"""Generate video and audio from a reference frame with MOVA-360p."""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from mova.datasets.transforms.custom import crop_and_resize
from mova.diffusion.pipelines.pipeline_mova import MOVA
from mova.utils.data import save_video_with_audio
from PIL import Image
from torch.distributed.device_mesh import DeviceMesh

from tianyi.models.video_diffusion import read_requests


def load_pipeline(checkpoint, device):
    pipe = MOVA.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_group_offload(
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=True,
        low_cpu_mem_usage=True,
    )
    return pipe


def generate(pipe, mesh, request, sampling):
    with Image.open(request["image"]) as source:
        image = crop_and_resize(
            source.convert("RGB"), height=sampling["height"], width=sampling["width"]
        )
    seed = request["seed"]
    torch.manual_seed(seed)
    video, audio = pipe(
        prompt=request["prompt"], image=image, seed=seed, cp_mesh=mesh, **sampling
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_video_with_audio(
        video[0],
        audio[0].cpu().squeeze(),
        str(output),
        fps=sampling["video_fps"],
        sample_rate=pipe.audio_sample_rate,
        quality=9,
    )


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        mesh = DeviceMesh("cuda", [[0]], mesh_dim_names=("dp", "cp"))["cp"]
        pipe = load_pipeline(checkpoint, device)
        for request in requests:
            generate(pipe, mesh, request, config["sampling"])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

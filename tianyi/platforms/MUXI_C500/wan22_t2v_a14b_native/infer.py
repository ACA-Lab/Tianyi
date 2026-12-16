"""Generate Wan2.2 T2V-A14B video on two MetaX C500 cards."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from torch.multiprocessing import spawn

from tianyi.models.video_diffusion import read_requests

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan22_t2v_a14b_native/config.json"
)


def defer_decode(latents):
    return [latents[0].detach().cpu()]


def denoise(rank, checkpoint, sampling, request, latent):
    torch.cuda.set_device(rank)
    from wan.configs import WAN_CONFIGS
    from wan.text2video import WanT2V

    dist.init_process_group(
        "nccl", init_method="tcp://127.0.0.1:29306", rank=rank, world_size=2
    )
    pipe = WanT2V(
        config=WAN_CONFIGS["t2v-A14B"],
        checkpoint_dir=checkpoint,
        device_id=rank,
        rank=rank,
        dit_fsdp=True,
        t5_cpu=True,
        use_sp=True,
    )
    if rank == 0:
        pipe.vae.decode = defer_decode
    result = pipe.generate(request["prompt"], seed=request["seed"], **sampling)
    if rank == 0:
        torch.save(result, latent)
    dist.destroy_process_group()


def decode(rank, checkpoint, latent, output, fps):
    torch.cuda.set_device(rank)
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae2_1 import Wan2_1_VAE
    from wan.utils.utils import save_video

    cfg = WAN_CONFIGS["t2v-A14B"]
    device = torch.device("cuda", rank)
    vae = Wan2_1_VAE(vae_pth=str(Path(checkpoint) / cfg.vae_checkpoint), device=device)
    z = torch.load(latent, map_location=device, weights_only=True)
    with torch.amp.autocast("cuda", dtype=cfg.param_dtype), torch.no_grad():
        video = vae.decode([z])[0]
    rendered = latent.with_suffix(".mp4")
    save_video(
        video[None], str(rendered), fps=fps, nrow=1, normalize=True, value_range=(-1, 1)
    )
    rendered.replace(output)


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            latent = Path(directory) / "latent.pt"
            # Both FSDP workers must exit before the VAE can allocate its buffers.
            spawn(
                denoise,
                args=(checkpoint, config["sampling"], request, latent),
                nprocs=2,
            )
            spawn(decode, args=(checkpoint, latent, output, config["fps"]), nprocs=1)


if __name__ == "__main__":
    main()

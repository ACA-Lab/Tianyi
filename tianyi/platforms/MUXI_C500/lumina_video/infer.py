"""Generate Lumina-Video f24R960 clips on one MetaX C500."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from generate import set_sequence_parallel

from tianyi.models.lumina_video.infer import CONFIG, load_model, save_video
from tianyi.models.video_diffusion import read_requests


def phase_decoder(sampler):
    decode = sampler.vae.decode

    def decode_on_c500(latent, *args, **kwargs):
        sampler.model.to("cpu")
        sampler.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        sampler.vae.to("cuda:0")
        return decode(latent.to("cuda:0"), *args, **kwargs)

    return decode_on_c500


def main():
    requests = read_requests(__doc__)
    torch.cuda.set_device(0)
    torch.set_num_threads(8)
    with TemporaryDirectory() as work:
        rendezvous = (Path(work) / "nccl").as_uri()
        dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
        try:
            set_sequence_parallel(1)
            sampler = load_model(json.loads(CONFIG.read_text()), vae_device="cpu")
            sampler.vae.decode = phase_decoder(sampler)
            for request in requests:
                save_video(
                    sampler, request["prompt"], request["seed"], Path(request["output"])
                )
                sampler.vae.to("cpu")
                torch.cuda.empty_cache()
                sampler.model.to("cuda:0")
                sampler.text_encoder.to("cuda:0")
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

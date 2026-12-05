"""Sample the complete latent before launching the spatial decoder."""

import argparse
from pathlib import Path

import torch
from genmo.mochi_preview import pipelines as mochi
from musicinfuser_source import process_audio, set_seed

from tianyi.models.musicinfuser.infer import FRAMES


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dit")
    parser.add_argument("adapter")
    parser.add_argument("text_encoder")
    parser.add_argument("audio_encoder")
    parser.add_argument("audio")
    parser.add_argument("prompt")
    parser.add_argument("seed", type=int)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()

    set_seed(args.seed)
    embedding, soundtrack = process_audio(
        args.audio, FRAMES, str(args.work), args.audio_encoder
    )
    device = torch.device("cuda:0")
    factory = mochi.T5ModelFactory(model_dir=args.text_encoder)
    text = factory.get_model(local_rank=0, device_id="cpu", world_size=1)
    tokenizer = mochi.t5_tokenizer(args.text_encoder)
    with mochi.move_to_device(text, device):
        conditioning = mochi.get_conditioning(
            tokenizer=tokenizer,
            encoder=text,
            device=device,
            batch_inputs=False,
            prompt=args.prompt,
            negative_prompt="",
        )
    del text
    torch.cuda.empty_cache()
    dit = mochi.DitModelFactory(
        model_path=args.dit,
        lora_path=args.adapter,
        model_dtype="bf16",
        audio_mode="cross_attn",
    ).get_model(
        local_rank=0, device_id="cpu", world_size=1, fast_init=False, strict_load=False
    )
    dit.to(dtype=torch.bfloat16)
    with mochi.move_to_device(dit, device):
        latent = mochi.sample_model(
            device,
            dit,
            conditioning,
            embedding.cuda(),
            height=480,
            width=848,
            num_frames=FRAMES,
            num_inference_steps=64,
            sigma_schedule=mochi.linear_quadratic_schedule(64, 0.025),
            cfg_schedule=[6.0] * 64,
            seed=args.seed,
        )
        torch.save(latent.cpu().contiguous(), args.work / "latents.pt")
    (args.work / "soundtrack.txt").write_text(soundtrack)


if __name__ == "__main__":
    main()

"""Generate videos with Linum-v2 720p."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from linum_v2.models.text2video import Linum_v2_Text2Video


def main(device="cuda", *, writer=None):
    if writer is None:
        from torchvision.io import write_video

        writer = write_video

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/linum_v2_720p.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=["dit/720p.safetensors", "t5/*", "vae/vae.safetensors"],
        )
    )
    model = Linum_v2_Text2Video.from_pretrained(
        checkpoint_path=str(checkpoint / "dit/720p.safetensors"),
    ).eval()
    for request in requests:
        # The decoder offloads the DiT after each denoising pass.
        model.to(device)
        frames = model.generate(
            input_prompt=request["prompt"],
            seeds=[request["seed"]],
            t5_tokenizer_path=str(checkpoint / "t5/tokenizer"),
            t5_model_path=str(checkpoint / "t5/text_encoder"),
            vae_weights_path=str(checkpoint / "vae/vae.safetensors"),
            device=device,
            **config["sampling"],
        )[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        writer(
            str(output),
            frames.permute(1, 2, 3, 0).cpu(),
            fps=config["fps"],
            video_codec="h264",
            options={"crf": "18"},
        )


if __name__ == "__main__":
    main()

"""Generate a talking portrait with the native SoulX-FlashTalk pipeline."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import parse_video_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")
    for request in requests:
        for field in ("image", "audio", "output"):
            request[field] = Path(request[field]).resolve()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    wav2vec = snapshot_download(**config["wav2vec"])
    # The author resolves its YAML relative to its source directory.
    os.chdir(os.environ["FLASHTALK_SOURCE"])
    import generate_video

    generate_video.get_pipeline = lru_cache(maxsize=1)(generate_video.get_pipeline)
    for request in requests:
        output = request["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        generate_video.generate(
            argparse.Namespace(
                ckpt_dir=checkpoint,
                wav2vec_dir=wav2vec,
                input_prompt=request["prompt"],
                cond_image=str(request["image"]),
                audio_path=str(request["audio"]),
                base_seed=request["seed"],
                cpu_offload=True,
                audio_encode_mode="stream",
                save_file=str(output),
                initial_noise=request.get("initial_noise"),
            )
        )


if __name__ == "__main__":
    main()

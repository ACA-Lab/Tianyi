"""Generate a talking-head video from a portrait and speech audio."""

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
    args, requests = parse_video_requests(parser, image_only=True)
    if args.requests is None and args.audio is None:
        parser.error("--image requires --audio")
    for request in requests:
        for field in ("image", "audio", "output"):
            request[field] = Path(request[field]).resolve()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    wav2vec = snapshot_download(**config["wav2vec"])

    # Upstream loads its inference YAML relative to the source directory.
    os.chdir(os.environ["FLASHHEAD_SOURCE"])
    import generate_video

    generate_video.get_pipeline = lru_cache(maxsize=1)(generate_video.get_pipeline)
    for request in requests:
        output = request["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        options = argparse.Namespace(
            ckpt_dir=checkpoint,
            wav2vec_dir=wav2vec,
            model_type="lite",
            base_seed=request["seed"],
            cond_image=str(request["image"]),
            cond_image_dir=None,
            audio_path=str(request["audio"]),
            save_file=str(output),
            audio_encode_mode="stream",
            use_face_crop=True,
        )
        generate_video._validate_args(options)
        generate_video.generate(options)


if __name__ == "__main__":
    main()

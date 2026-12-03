"""Generate with the dense BF16 FastWan QAD transformer and tiny Wan decoder."""

import json
from argparse import Namespace
from pathlib import Path

import imageio
from FastWan_QAD_TAEHV import TaehvDecoder, build_generator
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = snapshot_download(**config["checkpoint"])
    decoder_path = hf_hub_download(**config["decoder"])
    generator = build_generator(
        Namespace(
            model=snapshot,
            baseline=True,
            no_compile=True,
            distilled_model="",
            taehv=True,
            num_gpus=1,
        )
    )
    try:
        decoder = TaehvDecoder(decoder_path)
        for row in requests:
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result = generator.generate(
                request={
                    "prompt": row["prompt"],
                    "sampling": {**config["sampling"], "seed": row["seed"]},
                    "output": {"save_video": False, "return_frames": True},
                }
            )
            frames = decoder.decode(result.samples)
            imageio.mimsave(
                str(output), frames, fps=config["sampling"]["fps"], format="mp4"
            )
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()

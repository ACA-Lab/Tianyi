"""Generate LTX-Video clips with the Candle CUDA sampler and Q5_K_M text encoder."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = Path(snapshot_download(**config["checkpoint"]))
    for row in requests:
        output = Path(row["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="ltx-video-") as tmp:
            subprocess.run(
                [
                    "/opt/tianyi/candle-video/ltx-video",
                    "--local-weights",
                    model,
                    "--unified-weights",
                    model / config["unified_checkpoint"],
                    "--prompt",
                    row["prompt"],
                    "--seed",
                    str(row["seed"]),
                    "--output-dir",
                    tmp,
                    *config["arguments"],
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-framerate",
                    "25",
                    "-start_number",
                    "0",
                    "-i",
                    Path(tmp) / "frame_%04d.png",
                    "-frames:v",
                    "97",
                    "-c:v",
                    "libx264rgb",
                    "-crf",
                    "0",
                    "-pix_fmt",
                    "rgb24",
                    output,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()

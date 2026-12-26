"""Generate 97-frame LTX-Video clips with Candle on MLU590."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.candle_ltx_video_098_2b.noise import write_noise

FFMPEG = "/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def main():
    requests = read_requests(__doc__)
    config = json.loads(
        Path("tianyi/models/candle_ltx_video_098_2b/config.json").read_text()
    )
    model = Path(snapshot_download(**config["checkpoint"]))
    arguments = config["arguments"]
    arguments[arguments.index("--device") + 1] = "mlu"
    frames = arguments[arguments.index("--num-frames") + 1]

    # torch_mlu_ops needs CPython symbols in the native Candle process.
    env = {**os.environ, "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libpython3.12.so.1.0"}
    for row in requests:
        output = Path(row["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="ltx-video-") as tmp:
            noise = write_noise(Path(tmp), row["seed"])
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
                    "--decode-noise-file",
                    noise,
                    *arguments,
                ],
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    FFMPEG,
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
                    frames,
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

"""Generate text-to-video with the native Wan2.2 TI2V-5B model."""

import json
import tempfile
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    from huggingface_hub import snapshot_download
    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    from wan.utils.utils import save_video

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = WanTI2V(
        config=WAN_CONFIGS["ti2v-5B"],
        checkpoint_dir=snapshot_download(**config["checkpoint"]),
        t5_cpu=True,
        convert_model_dtype=True,
    )
    for row in requests:
        video = pipe.generate(
            row["prompt"], img=None, seed=row["seed"], **config["sampling"]
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # The publisher's writer logs codec failures instead of raising them.
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            rendered = Path(tmp) / output.name
            save_video(
                video[None],
                str(rendered),
                fps=config["fps"],
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
            if not rendered.is_file() or not rendered.stat().st_size:
                raise RuntimeError(f"Wan failed to encode {output}")
            rendered.replace(output)


if __name__ == "__main__":
    main()

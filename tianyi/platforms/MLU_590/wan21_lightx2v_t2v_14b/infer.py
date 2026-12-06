"""Generate text-to-video clips with Wan2.1 T2V 14B on MLU590."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    requests = read_requests(__doc__)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/wan21_lightx2v_t2v_14b/config.json"
    )
    set_precision()

    from tianyi.models.wan_lightx2v import load_pipeline

    pipeline = load_pipeline(json.loads(config.read_text()))
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        pipeline.generate(
            prompt=request["prompt"], seed=request["seed"], save_result_path=str(output)
        )


if __name__ == "__main__":
    main()

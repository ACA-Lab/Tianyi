"""Transfer a flat-lay garment to a reference person with FASHN v1.5 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.fashn_vton_15.infer import TryOnWithLocalParser, edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.fashn_vton_15.dwpose import load_detector
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/fashn_vton_15/config.json"


class MLUTryOn(TryOnWithLocalParser):
    def __init__(self, weights_dir, parser_dir):
        super().__init__(weights_dir, parser_dir, device="mlu:0")

    def _setup_pose_model(self):
        self.pose_model = load_detector(Path(self.weights_dir) / "dwpose", self.device)


if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, pipeline=MLUTryOn),
        edit,
        CONFIG,
        __doc__,
        image_count=2,
        prompt_required=False,
    )

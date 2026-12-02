"""Generate and compare line maps using the published ControlNet annotators."""

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from .edge_f1 import tolerant_f1

REPOSITORY = "lllyasviel/Annotators"
REVISION = "982e7edaec38759d914a963c48c4726685de7d96"


class LineMaps:
    def __init__(self, detector, **options):
        self.detector = detector
        self.options = options

    def detect(self, image):
        return self.detector(
            image, detect_resolution=512, image_resolution=512, **self.options
        )

    def make_condition(self, image, _seed):
        return (
            self.detect(image)
            .convert("RGB")
            .resize((512, 512), Image.Resampling.BILINEAR)
        )

    def score(self, condition, generated):
        detected = self.detect(generated).convert("L").resize((512, 512))
        return tolerant_f1(
            np.asarray(condition.convert("L")) > 128, np.asarray(detected) > 128
        )


def load_method(name):
    from controlnet_aux.hed import HEDdetector
    from controlnet_aux.lineart import LineartDetector
    from controlnet_aux.mlsd import MLSDdetector

    methods = {
        "hed": (HEDdetector, ["ControlNetHED.pth"], {}),
        "scribble": (HEDdetector, ["ControlNetHED.pth"], {"scribble": True}),
        "lineart": (LineartDetector, ["sk_model.pth", "sk_model2.pth"], {}),
        "mlsd": (MLSDdetector, ["mlsd_large_512_fp32.pth"], {}),
    }
    detector, files, options = methods[name]
    directory = snapshot_download(REPOSITORY, revision=REVISION, allow_patterns=files)
    return LineMaps(detector.from_pretrained(directory).to("cuda:0"), **options)

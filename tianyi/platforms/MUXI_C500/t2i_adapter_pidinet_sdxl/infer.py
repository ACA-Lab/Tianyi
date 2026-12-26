"""Extract PiDiNet sketches on CPU and generate SDXL images on MetaX C500."""

from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download
from tianyi_pidinet.pidi import PidiNetDetector

from tianyi.models.t2i_adapter_pidinet_sdxl import infer


def load_components(config):
    cv2.setNumThreads(1)
    weights = Path(hf_hub_download(**config["edge_detector"]))
    detector = PidiNetDetector.from_pretrained(
        str(weights.parent), filename=weights.name, local_files_only=True
    ).to("cpu")
    return infer.load_pipeline(config), detector


if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    infer.run_cli(load_components, infer.generate, config, __doc__)

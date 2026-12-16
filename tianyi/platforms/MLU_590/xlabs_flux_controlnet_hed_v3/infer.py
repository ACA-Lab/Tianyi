"""Guide FLUX.1-dev with HED edges from a reference image on MLU590."""

from PIL import Image

from tianyi.platforms.MLU_590.xlabs_controlnet import run


def hed_annotator(config):
    from huggingface_hub import hf_hub_download
    from src.flux.util import Annotator

    from evaluation.geneval.prepare_xlabs_hed import condition_path

    detector = None

    def annotate(image, width, height):
        nonlocal detector
        path = condition_path(image)
        if path.is_file():
            with Image.open(path) as edges:
                return edges.convert("RGB")
        if detector is None:
            detector = Annotator(
                "hed",
                device="mlu:0",
                hed_checkpoint=hf_hub_download(**config["hed_detector"]),
            )
        return detector(image, width, height)

    return annotate


if __name__ == "__main__":
    run("xlabs_flux_controlnet_hed_v3", __doc__, annotator=hed_annotator)

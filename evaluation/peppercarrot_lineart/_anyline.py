"""Derive AnyLine manga maps with the pinned TEED and Erika detectors."""

import numpy as np
import torch
from custom_controlnet_aux.manga_line import LineartMangaDetector
from custom_controlnet_aux.manga_line.model_torch import res_skip
from custom_controlnet_aux.teed import TEDDetector
from custom_controlnet_aux.teed.ted import TED
from huggingface_hub import hf_hub_download
from PIL import Image
from skimage.morphology import remove_small_objects

TEED = {
    "repo_id": "TheMistoAI/MistoLine",
    "revision": "344915650d49be75168c2c20e67bb18cb4341ae3",
    "filename": "Anyline/MTEED.pth",
}
ERIKA = {
    "repo_id": "lllyasviel/Annotators",
    "revision": "982e7edaec38759d914a963c48c4726685de7d96",
    "filename": "erika.pth",
}


def load_detectors():
    torch.set_num_threads(8)
    teed = TED()
    teed.load_state_dict(
        torch.load(hf_hub_download(**TEED), map_location="cpu", weights_only=True)
    )
    manga = res_skip()
    weights = torch.load(
        hf_hub_download(**ERIKA), map_location="cpu", weights_only=True
    )
    manga.load_state_dict(
        {key.replace("module.", "", 1): value for key, value in weights.items()}
    )
    return TEDDetector(teed.eval()), LineartMangaDetector(manga.eval())


def lineart(image, edge_detector, manga_detector):
    pixels = np.asarray(image.convert("RGB"))
    edge = (
        edge_detector(pixels, detect_resolution=1280, output_type="np").astype(
            np.float32
        )
        / 255
    )
    manga = (
        manga_detector(pixels, detect_resolution=1280, output_type="np").astype(
            np.float32
        )
        / 255
    )
    layer = np.repeat(manga[:, :, :1], 3, axis=2)
    layer *= remove_small_objects(layer.astype(bool), min_size=36, connectivity=1)
    merged = np.where(layer != 0, 1 - (1 - layer) * (1 - edge), edge)
    return Image.fromarray((merged * 255).clip(0, 255).astype(np.uint8))

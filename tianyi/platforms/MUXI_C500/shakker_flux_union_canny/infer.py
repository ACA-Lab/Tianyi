"""Run Shakker Union Pro with Canny guidance on MetaX C500."""

import json
from itertools import groupby
from pathlib import Path

import torch

from tianyi.models.flux_controlnet import load_controlnet, load_pipeline
from tianyi.models.image_to_image import read_requests
from tianyi.models.shakker_flux_union_canny import infer as reference


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(reference.__file__).with_name("config.json").read_text())
    sampling = {**config["sampling"], "num_inference_steps": 24}
    torch.set_num_threads(4)
    requests.sort(key=reference.offload_mode)
    for mode, batch in groupby(requests, key=reference.offload_mode):
        pipe = load_pipeline(load_controlnet(config["controlnet"]), offload=mode)
        for request in batch:
            reference.generate(pipe, request, sampling)
        pipe.remove_all_hooks()
        del pipe


if __name__ == "__main__":
    main()

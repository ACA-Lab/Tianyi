"""Encode and score STS-B pairs with the MLU590 port."""

import torch

from evaluation.glue_stsb.score import main

if __name__ == "__main__":
    with torch.inference_mode():
        main("tianyi.platforms.MLU_590")

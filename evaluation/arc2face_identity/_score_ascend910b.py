"""Score Arc2Face portraits on CPU."""

import torch

from evaluation.arc2face_identity._score import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main(device="cpu")

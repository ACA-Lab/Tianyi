"""Score Vista4D frames with the CPU CLIP model."""

import os


def main():
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    from evaluation.vista4d_camera.score import main as score

    torch.set_num_threads(4)
    score(device="cpu")


if __name__ == "__main__":
    main()

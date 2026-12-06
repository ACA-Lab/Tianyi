from pathlib import Path

import torch

from tianyi.models.unconditional_ddpm import run_cli


def main(device="cuda"):
    torch.set_num_threads(4)
    run_cli(Path(__file__).with_name("config.json"), device=device)


if __name__ == "__main__":
    main()

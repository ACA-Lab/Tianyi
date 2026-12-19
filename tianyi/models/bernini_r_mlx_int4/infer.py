"""Generate Bernini-R video on CUDA from the published MLX INT4 checkpoint."""

from pathlib import Path

from tianyi.models.bernini_r_mlx_bf16.infer import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"), __doc__)

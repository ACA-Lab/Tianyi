"""Generate Bernini-R video from the published MLX BF16 checkpoint on C500."""

from tianyi.models.bernini_r_mlx_bf16.infer import main

if __name__ == "__main__":
    main(description=__doc__)

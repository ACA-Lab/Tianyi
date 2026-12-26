"""Generate text-to-video clips with Bernini-R MLX INT4 on MetaX C500."""

from pathlib import Path

from tianyi.models.bernini_r_mlx_int4 import infer

if __name__ == "__main__":
    infer.main(Path(infer.__file__).with_name("config.json"), __doc__)

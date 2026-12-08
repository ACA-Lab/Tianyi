"""Generate an eight-frame Hotshot-XL clip on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.hotshot_video import generate
from tianyi.models.hotshot_xl import infer

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    generate(Path(infer.__file__).with_name("config.json"))

"""Generate images with FLUX Monochrome Manga on MetaX C500."""

import torch

from tianyi.models.flux_monochrome_manga.infer import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main()

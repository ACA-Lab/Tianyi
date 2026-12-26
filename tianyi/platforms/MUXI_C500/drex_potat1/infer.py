"""Generate Potat1 clips with native ModelScope on MetaX C500."""

import numpy as np
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from tianyi.models.drex_potat1.infer import main as generate


def main():
    # The published VQGAN checkpoint stores Lightning metadata and a NumPy scalar.
    with torch.serialization.safe_globals(
        [ModelCheckpoint, np.dtype, np.dtypes.Float64DType, np.core.multiarray.scalar]
    ):
        generate()


if __name__ == "__main__":
    main()

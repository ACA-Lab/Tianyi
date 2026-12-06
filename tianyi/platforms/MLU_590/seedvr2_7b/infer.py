"""Restore a sequence of RGB frames with SeedVR2 7B on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.seedvr2_7b.infer import (  # noqa: F401
    load_model,
    main,
    restore_sequence,
)

if __name__ == "__main__":
    main(variants=("standard",))

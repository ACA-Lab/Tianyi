"""Run the pinned Kontext Try-On workflow on MLU590."""

import sys

import torch_mlu  # noqa: F401

if __name__ == "__main__":
    sys.modules["xformers"] = None
    from tianyi.models.kontext_tryon.infer import main

    main(face_provider="CPU")

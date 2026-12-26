"""Restore images with DiffBIR v1 and SwinIR on MetaX C500."""

from tianyi.models.diffbir_v1_general.infer import load_model, main, upscale

__all__ = ["load_model", "upscale"]


if __name__ == "__main__":
    main()

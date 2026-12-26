"""Reconstruct a shape from three labeled views on MetaX C500."""

from tianyi.models.hunyuan3d_2mv.infer import main, reconstruct

__all__ = ["reconstruct"]

if __name__ == "__main__":
    main()

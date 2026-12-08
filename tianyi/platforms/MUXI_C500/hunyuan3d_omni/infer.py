"""Generate a bounding-box-conditioned mesh on MetaX C500."""

from tianyi.models.hunyuan3d_omni.infer import main, reconstruct

__all__ = ["reconstruct"]

if __name__ == "__main__":
    main()

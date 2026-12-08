"""Generate a mesh from three reconstructed parts on MetaX C500."""

from tianyi.models.partcrafter.infer import main, reconstruct

__all__ = ["reconstruct"]

if __name__ == "__main__":
    main()

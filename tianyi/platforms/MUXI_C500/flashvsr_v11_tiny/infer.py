"""Restore video with the FlashVSR v1.1 Tiny checkpoint on MetaX C500."""

from tianyi.models.flashvsr_v11_tiny.infer import load_model, main

if __name__ == "__main__":
    main(load_model)

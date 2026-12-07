"""Encode text with the XLabs FLUX T5 encoder on MetaX C500."""

from tianyi.models.xlabs_xflux_text_encoders.infer import main

if __name__ == "__main__":
    main("cuda:0")

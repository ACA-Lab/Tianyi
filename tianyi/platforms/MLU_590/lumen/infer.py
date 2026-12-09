"""Relight a video on MLU590."""

from tianyi.models.lumen.infer import main

if __name__ == "__main__":
    main(device="mlu:0")

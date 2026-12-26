"""Estimate camera parameters with Puffin Base on MLU590."""

from tianyi.models.puffin.infer import main

if __name__ == "__main__":
    main("mlu:0")

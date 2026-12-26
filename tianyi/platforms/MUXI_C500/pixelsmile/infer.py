"""Run PixelSmile with component offload on MetaX C500."""

from tianyi.models.pixelsmile.infer import main

if __name__ == "__main__":
    main(cpu_offload=True)

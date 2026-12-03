"""Evaluate 50 unpaired Fashion-TB outfits with the ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="fashion_tb", settings="fashion_tb.json")

"""Evaluate the enhanced TIMIR photographs with the ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="timir_lowlight", settings="config.json", ascend=True)

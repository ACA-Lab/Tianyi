"""Evaluate LaMa's masked reconstructions on MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(models=("lama_onnx",), benchmark="lama_imgedit")

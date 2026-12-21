"""Evaluate C500 lineart colorization with the A100 ImgEdit Judge."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(models=("klein_refcontrol_lineart",), benchmark="peppercarrot_lineart")

"""Evaluate reference-based colorization of 50 Pepper&Carrot pages."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="peppercarrot_color")

"""Evaluate the synchronized PaintUnicorn perspective-repair task."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(ascend=True, benchmark="paintunicorn")

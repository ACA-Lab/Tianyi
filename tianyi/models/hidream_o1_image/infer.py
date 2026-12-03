"""Edit a reference image with the full BF16 HiDream O1 image model."""

from pathlib import Path

from tianyi.models.hidream_o1 import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__, editing=True)

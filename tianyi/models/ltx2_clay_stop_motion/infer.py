"""Generate video with the LTX-2 Clay Stop Motion adapter."""

from pathlib import Path

from tianyi.models.ltx19_t2v import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent, __doc__)

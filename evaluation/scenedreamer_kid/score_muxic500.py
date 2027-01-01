"""Score the C500 landscapes on CPU."""

from pathlib import Path

from evaluation.scenedreamer_kid.score import score

if __name__ == "__main__":
    score(Path("/outputs"), device="cpu")

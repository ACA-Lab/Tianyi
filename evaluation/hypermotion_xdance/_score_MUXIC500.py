"""Score HyperMotion clips after the pipeline drops the first frame."""

from pathlib import Path

from evaluation.xdance_video_control._score import score

if __name__ == "__main__":
    score(Path("/outputs"), expected_frames=32, device="cpu")

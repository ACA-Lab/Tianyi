"""Score the X-Dance control videos with the shared DINO CPU evaluator."""

from pathlib import Path

from evaluation.xdance_video_control._score import score

if __name__ == "__main__":
    score(Path("/outputs"), expected_frames=33, device="cpu")

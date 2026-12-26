"""Measure pose alignment with the OpenPose body detector on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.annotators_openpose.infer import load_detector

from .score import score

if __name__ == "__main__":
    score(Path("/outputs"), detector=load_detector())

"""Prepare the fixed X-Dance videos and references for SCAIL-2."""

from pathlib import Path

from evaluation.scail_preview_xdance._dataset import prepare

if __name__ == "__main__":
    prepare(Path("/outputs"), Path(__file__).with_name("fixtures.json"))

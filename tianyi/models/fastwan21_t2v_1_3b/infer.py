"""Generate video with FastWan2.1 T2V-1.3B in the native FastVideo DMD runtime."""

from pathlib import Path

from tianyi.models.fastwan_dmd import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)

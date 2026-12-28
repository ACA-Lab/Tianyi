"""Generate a video with URSA-1.7B-FSQ320 on Ascend 910B."""

from pathlib import Path

from tianyi.platforms.Ascend_910B.ursa import run

CONFIG = Path(__file__).resolve().parents[3] / "models/ursa_17b_fsq320/config.json"

if __name__ == "__main__":
    run(CONFIG, __doc__)

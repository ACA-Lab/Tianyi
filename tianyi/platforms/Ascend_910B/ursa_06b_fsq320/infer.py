"""Generate a video with URSA-0.6B-FSQ320 on Ascend 910B."""

from pathlib import Path

from tianyi.platforms.Ascend_910B.ursa import run

CONFIG = Path(__file__).resolve().parents[3] / "models/ursa_06b_fsq320/config.json"

if __name__ == "__main__":
    run(CONFIG, __doc__)

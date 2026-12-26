"""Run PhyMotion Causal Forcing on MLU590."""

from pathlib import Path

from tianyi.models.phymotion_causal_forcing.infer import main

if __name__ == "__main__":
    main(author=Path("/opt/tianyi/phymotion"))

"""Run the LHM-1B-HF reconstruction on MetaX C500."""

from pathlib import Path

from tianyi.platforms.MUXI_C500.lhm_1b.infer import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[3] / "models/lhm_1b_hf/config.json")

"""Run the FP8 OneReward checkpoint with BF16 compute on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.onereward.infer import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[3] / "models/onereward_fp8/config.json")

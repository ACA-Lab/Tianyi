"""Run the AISHELL-1 scoring loop on MLU590."""

import sys

if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    from evaluation.aishell1_pretraining.score import main

    main("tianyi.platforms.MLU_590")

"""Score paired character replacements on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
    main(
        models=("qwen_monochrome_charachange",),
        benchmark="character_replacement",
        judge_device_map="auto",
        judge_pythonpaths={"qwen_monochrome_charachange": "/opt/tianyi/imgedit-judge"},
    )

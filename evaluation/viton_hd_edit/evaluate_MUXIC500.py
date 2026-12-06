"""Evaluate FASHN try-on on the fixed VITON-HD pairs with MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=("fashn_vton_15",),
        benchmark="viton_hd_edit",
        settings="viton.json",
        judge_pythonpaths={
            "fashn_vton_15": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
    )

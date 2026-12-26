"""Evaluate garment extraction and try-on models on the fixed VITON-HD pairs with MetaX C500."""

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        models=(
            "fashn_vton_15",
            "catvton_flux_beta",
            "cat_tryoff_flux",
            "leffa",
            "kontext_tryon",
            "idm_vton",
            "imagdressing",
            "krea2_outfit_transfer",
        ),
        benchmark="viton_hd_edit",
        settings="viton.json",
        judge_pythonpaths={
            "imagdressing": "/opt/tianyi/imgedit-judge",
            "idm_vton": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "krea2_outfit_transfer": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "fashn_vton_15": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "catvton_flux_beta": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "cat_tryoff_flux": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "leffa": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "kontext_tryon": "/opt/tianyi/imgedit-judge:/opt/tianyi/qwen-edit",
        },
    )

"""Evaluate garment extraction or outfit transfer with VITON-HD references."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="viton_hd_edit",
        settings="viton.json",
        ascend=True,
        judge_pythonpaths={"idm_vton": "/opt/wan:/opt/comfy-qwen"},
        fast_processor_models={"fashn_vton_15", "leffa"},
    )

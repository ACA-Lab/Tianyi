"""Evaluate SCAIL-Preview Q4_K_M on X-Dance with MetaX C500."""

from evaluation.xdance_video_control.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        model="scail_preview_q4_k_m",
        prepare_module="evaluation.scail_preview_xdance.evaluate",
        prepare_args=("--prepare-only",),
    )

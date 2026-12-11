"""Evaluate SCAIL-2 Q6_K on X-Dance with MetaX C500."""

from evaluation.xdance_video_control.evaluate_MUXIC500 import main

if __name__ == "__main__":
    main(
        model="scail2_q6_k",
        prepare_module="evaluation.scail2_xdance.evaluate",
        prepare_args=("--prepare-only",),
    )

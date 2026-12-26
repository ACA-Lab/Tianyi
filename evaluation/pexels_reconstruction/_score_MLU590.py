"""Reconstruct and score the Pexels clips in the MLU590 container."""

from tianyi.platforms.MLU_590.lightx2v_wan21_vae.infer import configure_runtime

if __name__ == "__main__":
    configure_runtime()

    from evaluation.pexels_reconstruction.score import main

    main(device="mlu:0")

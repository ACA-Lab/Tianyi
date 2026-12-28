"""Score ThinkSound Light on the 100 archived VGGSound test clips."""

from evaluation.vggsound_thinksound.evaluate import main

if __name__ == "__main__":
    main(
        inference_module="tianyi.platforms.Ascend_910B.thinksound.infer",
        score_device="cpu",
        verify_clips=True,
    )

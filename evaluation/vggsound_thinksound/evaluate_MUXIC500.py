"""Generate ThinkSound audio and score the frozen VGGSound clips on MetaX C500."""

from evaluation.vggsound_thinksound.evaluate import main

if __name__ == "__main__":
    main(
        inference_module="tianyi.platforms.MUXI_C500.thinksound.infer",
        score_device="cpu",
    )

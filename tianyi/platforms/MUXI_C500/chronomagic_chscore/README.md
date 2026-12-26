# ChronoMagic-Bench CHScore on MetaX C500

[CHScore](https://github.com/PKU-YuanGroup/ChronoMagic-Bench/tree/e6b75ffc53c20dfea9c1704024d5167845534b63)
tracks points across video frames to measure temporal coherence.
C500 and A100 use a grid size of 30 and a cut threshold of 0.1.

## Inference

Follow the [C500 setup](../README.md#setup) and save a video as
`outputs/clip.mp4`. The first run downloads the
[CoTracker 2 checkpoint](https://huggingface.co/BestWishYsh/ChronoMagic-Bench/blob/8ed0746ec6b8a54901e13d103a47ee3fcbcbed13/CHScore/cotracker2.pth) from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/chronomagic_chscore/run.sh \
  --videos /outputs/clip.mp4 --output /outputs/scores.json
```

## Evaluation

The [VBench evaluation](../../../../evaluation/chronomagic_vbench/README.md) downloads 30 videos and compares CHScore rankings with human motion-smoothness preferences for 15 pairs.

```bash
python3 -m evaluation.chronomagic_vbench.evaluate_MUXIC500
```

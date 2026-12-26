# SAMA-14B frame-text alignment

The [case list](fixtures.json) selects five examples each for adding, removing
and replacing objects and for changing the video style. Both platforms download
the same 20 clips from [ReCo-Bench](https://huggingface.co/datasets/HiDream-ai/ReCo-Bench)
and use seed 42 plus the original case position. The seed controls video noise.
SAMA samples semantic noise from the device's default generator, so reruns can vary.

## MetaX C500

Follow the [SAMA-14B setup](../../tianyi/platforms/MUXI_C500/sama_14b/README.md#inference)
and run from the repository root.

```sh
python3 -m evaluation.sama_reco_bench.evaluate_MUXIC500
```

Each edit produces 49 frames at 832 × 480. The evaluator extracts frames
0, 7, 14, 21, 27, 34, 41 and 48 and runs [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14)
on CPU. It averages frame-to-instruction cosine similarity within each clip,
then gives each clip equal weight. This measures text alignment only. The
official ReCo-Bench edit quality assessment is outside its scope.

The videos and `clip_alignment.json` are saved in `outputs/sama_reco_bench/`.
Use `--score-only` to score the existing videos again.

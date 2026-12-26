# FLUX.1 Lite 8B on MetaX C500

[FLUX.1 Lite 8B](https://huggingface.co/Freepik/flux.1-lite-8B) is Freepik's
distilled text-to-image model. The first run downloads the checkpoint pinned
in the [A100 configuration](../../../models/flux_lite_8b/config.json).
The full pipeline, including the VAE, runs in BF16 on one card.

## Generate an image

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/flux_lite_8b/run.sh \
  --prompt 'A glass paperweight shaped like a pear, afternoon light' \
  --seed 42 --output /outputs/flux_lite_8b/pear.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux1-lite-8b) generates
one 1024 × 1024 image for each of the first 100 prompts. It uses 28 steps,
guidance 3.5, a T5 limit of 512 tokens and CPU seeds 42–141. The detector
scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lite_8b
```

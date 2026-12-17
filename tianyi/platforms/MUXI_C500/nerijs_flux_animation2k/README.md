# Animation2K on MetaX C500

[Animation2K](https://huggingface.co/nerijs/animation2k-flux) is a LoRA for
[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) that gives
images the look of early 2000s animation. The runner sets the adapter
strength to 1.2 as recommended by the author.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card. The first run downloads
FLUX.1-dev from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/nerijs_flux_animation2k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. Each image uses 20 BF16 steps at 512 × 512 with guidance 3.5
and a 256-token limit. For comparison on A100, set the same LoRA strength
of 1.2 before generation.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nerijs_flux_animation2k
```

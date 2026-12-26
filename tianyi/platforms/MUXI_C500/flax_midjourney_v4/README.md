# Flax Midjourney v4 Diffusion on MetaX C500

[Flax Midjourney v4 Diffusion](https://huggingface.co/flax/midjourney-v4-diffusion)
generates 512 × 512 images from text. The runner loads the original Flax weights
from Hugging Face. The text encoder, U-Net and VAE run in FP32 on C500.
JAX generates the initial noise and runs the Flax PNDM scheduler on CPU.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card.

```sh
bash tianyi/platforms/MUXI_C500/flax_midjourney_v4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. Both platforms use the [same settings](../../../models/flax_midjourney_v4/config.json)
for 50 PNDM steps with guidance 7.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flax_midjourney_v4
```

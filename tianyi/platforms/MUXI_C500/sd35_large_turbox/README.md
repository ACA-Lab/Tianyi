# TensorArt SD3.5 Large TurboX on MetaX C500

TurboX is a distilled text-to-image model based on Stable Diffusion 3.5
Large. The first run downloads the [Diffusers checkpoint](https://huggingface.co/tensorart/stable-diffusion-3.5-large-TurboX/tree/23edf37b1f32734c2a2fdb4374b35bf9c76a063c)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to your card's render node and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/sd35_large_turbox/run.sh \
  --prompt 'a lighthouse by the sea at dusk, clouds, warm light' --seed 42 \
  --output /outputs/sd35_large_turbox/example.png
```

The C500 launcher calls the [A100 entry point](../../../models/sd35_large_turbox/infer.py)
with the same [configuration](../../../models/sd35_large_turbox/config.json).
Both use the publisher's Diffusers settings of 768 × 1024 pixels, eight
steps and guidance 1.5. Model CPU offload and tiled VAE decoding reduce
memory use during FP16 inference.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses a device generator
with seeds 42–594 for the 553 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_turbox --full
```

Images and scores go to `outputs/sd35_large_turbox/geneval553_muxic500/`.
Use `--score-only` to score existing images.

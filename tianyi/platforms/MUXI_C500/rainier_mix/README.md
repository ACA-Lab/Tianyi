# RainierMix V2.5 on MetaX C500

RainierMix generates illustrations from text. The first run downloads the
[corrected V2.5 checkpoint](https://huggingface.co/Hemlok/RainierMix/tree/46f8c7f9d4fc343ed31cc3411cca43c65b78f3d9/Modified-Model/V2.5)
and the [Stable Diffusion 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. From the repository
root, run the following command.

```bash
bash tianyi/platforms/MUXI_C500/rainier_mix/run.sh \
  --prompt 'a watercolor illustration of a lighthouse on a cliff' --seed 42 \
  --output /outputs/rainier_mix/lighthouse.png
```

The [V2.5 settings](config.json) use 50 DDIM steps, guidance 7.5 and the
penultimate CLIP layer (`clip_skip=1` in Diffusers). The text encoder and
U-Net run in FP16. The bundled VAE decodes in FP32 to avoid overflow at
512 × 512.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on all 553 prompts
with CPU seeds 42–594. GenEval averages accuracy across six categories.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rainier_mix --full
```

Images and scores are saved in `outputs/rainier_mix/geneval553_muxic500/`.

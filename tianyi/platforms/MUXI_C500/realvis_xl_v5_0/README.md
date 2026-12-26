# RealVisXL v5.0 on MetaX C500

RealVisXL v5.0 is an SDXL model for photorealistic images. The launcher
downloads the [FP16 components](https://huggingface.co/SG161222/RealVisXL_V5.0/tree/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc)
from Hugging Face. It follows the [author's recommendation](https://huggingface.co/SG161222/RealVisXL_V5.0/blob/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc/README.md)
for DPM++ 2M Karras and the negative prompt. Each image uses 50 steps,
guidance 7 and a 1024 × 1024 canvas. The VAE decodes in FP32.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. From the repository root,
run one prompt with a CPU generator.

```bash
bash tianyi/platforms/MUXI_C500/realvis_xl_v5_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v5_0/bench.png
```

## Evaluation

Use [GenEval](../../../../evaluation/geneval/MUXI_C500.md#realvisxl-v50)
to generate one image per prompt with CPU seeds 42–594 and score all six
categories. For an A100 comparison, use this same [entry point](infer.py)
and [settings](config.json). The archived A100 preset uses 25 Euler a steps.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v5_0 --full
```

Results are saved in `outputs/realvis_xl_v5_0/geneval553_muxic500/`.
Add `--score-only` to score the existing images.

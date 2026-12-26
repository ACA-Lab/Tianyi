# Anything V3.0 on MLU590

Anything V3.0 is a Stable Diffusion model for anime illustrations. This
entry uses [Anything-V3.0.ckpt](https://huggingface.co/xiaolxl/Stable-diffusion-models/blob/04b1404d4c2c891bc9941746a13fb8ac4e19dbbc/Anything-V3.0.ckpt)
from the xiaolxl collection. The launcher downloads the checkpoint and SD 1.5
configuration from Hugging Face on first use.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```bash
bash tianyi/platforms/MLU_590/anything_v3_xiaolxl/run.sh \
  --prompt 'a hilltop village at sunset, anime illustration' --seed 42 \
  --output /outputs/anything_v3_xiaolxl/village.png
```

The [A100 settings](../../../models/anything_v3_xiaolxl/config.json) use
512 × 512 images, 50 PNDM steps and guidance 7.5. The CPU draws the initial
noise. On MLU590 the text encoder and U-Net use FP16 and the VAE decodes in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v3_xiaolxl
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with seeds 42–141. The result in `outputs/anything_v3_xiaolxl/geneval100-mlu590/geneval_metrics.json`
averages the accuracies for 80 single-object and 20 two-object prompts.

# Waifu Diffusion v1.3 on MLU590

[Waifu Diffusion v1.3](https://huggingface.co/hakurei/waifu-diffusion-v1-3)
is a Stable Diffusion fine-tune for anime illustrations. The first run
downloads the FP16 checkpoint, SD v1 configuration and CLIP text encoder
from Hugging Face. The [A100 configuration](../../../models/waifu_diffusion_v1_3/config.json)
pins all three.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
One MLU runs the text encoder, UNet and VAE. A CPU generator supplies the
initial noise. The sampler uses 20 PNDM steps and guidance 7.5 at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/waifu_diffusion_v1_3/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion_v1_3/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores 80 single-object prompts and
20 two-object prompts. Both groups have equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model waifu_diffusion_v1_3
```

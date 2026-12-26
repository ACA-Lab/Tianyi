# NSFW Uncensored on MLU590

[NSFW Uncensored](https://huggingface.co/Heartsync/NSFW-Uncensored/tree/bb9557b6ffc57b1353ae94685e2650f307b4c19a)
is a text-to-image checkpoint based on SDXL. The [A100 configuration](../../../models/nsfw_uncensored/config.json)
sets the image size to 768 × 768, with 20 Euler steps and guidance 7.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The loader downloads the checkpoint and VAE configuration from Heartsync.
The [VAE weights](https://huggingface.co/segmind/SSD-1B/blob/60987f37e94cd59c36b1cba832b9f97b57395a10/vae/diffusion_pytorch_model.safetensors)
from Segmind match the archived file byte for byte. The pipeline loads in
FP16 and uses FP32 for VAE decoding.

```bash
tianyi/platforms/MLU_590/nsfw_uncensored/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts on MLU590 with seeds 42–141. The CPU detector scores
80 single-object and 20 two-object images. The final score averages the two
category accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nsfw_uncensored
```

# Replicant v1.0 on MLU590

[Replicant](https://huggingface.co/gsdf/Replicant-V1.0/tree/3790fbea66864a5edfc70b4676d683f452e4a8b5)
is a Waifu Diffusion 1.5 beta fine-tune for illustrated portraits. The
author’s first example uses the re-badprompt embedding and DPM++ 2M Karras
with guidance 10. The first pass takes 20 steps at 640 × 960. A second
20-step pass enlarges the latent by 1.6× and denoises it at strength 0.6.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the checkpoint and embedding from Hugging Face and the
[SD 2.1 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1)
from ModelScope. Both passes use FP16 and draw noise on the CPU with the same seed.

```bash
bash tianyi/platforms/MLU_590/replicant_v1_0/run.sh --prompt 'a portrait of a violinist in a garden' \
    --seed 42 --output /outputs/replicant_v1_0/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the final 1024 × 1536 images
for the first 100 prompts, with seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_v1_0
```

# Evt V3 on MLU590

[Evt V3](https://huggingface.co/haor/Evt_V3) is a Stable Diffusion checkpoint for text-to-image generation. The text encoder and UNet run in FP16, and the VAE decodes in FP32. On MLU590, the UNet’s 3 × 3 convolutions accumulate in FP32 and round to FP16 before adding the bias.

## Inference

Run from the repository root. The first run downloads the [same checkpoint as A100](../../../models/evt_v3/config.json) from Hugging Face. Both platforms use 50 DDIM steps, guidance 7.5 and a CPU generator for the initial noise.

```bash
bash tianyi/platforms/MLU_590/evt_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v3/bench.png
```

## GenEval

The [evaluation](../../../../evaluation/geneval/README.md) generates one 512 × 512 image for each of 100 prompts with seeds 42–141. MLU590 scored 69/80 on single objects and 7/20 on two objects. The mean of the two rates was **0.60625** on both platforms.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model evt_v3
```

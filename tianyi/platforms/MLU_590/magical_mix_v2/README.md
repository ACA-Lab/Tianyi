# MagicalMix v2 on MLU590

MagicalMix v2 is a Stable Diffusion 1.5 checkpoint for anime-style illustrations. Both platforms use the Softer preset with Euler ancestral at 40 steps, CFG 8 and CLIP skip 2. The shared configuration starts at 512 × 768 and upsamples the latent twice in each dimension before a 30-step second pass at 0.5 denoising strength. [Model card](https://huggingface.co/mekabu/MagicalMix_v2/tree/8154b4bf3b9798bed2d71c50645222a6b0a526f0) · [Configuration](../../../models/magical_mix_v2/config.json)

```sh
bash tianyi/platforms/MLU_590/magical_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/magical_mix_v2/bench.png
```

The evaluator generates the first 100 GenEval prompts with seeds 42–141 and scores the resulting images on MLU590. The paired Softer runs scored 0.6375 on MLU590 and 0.6625 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model magical_mix_v2
```

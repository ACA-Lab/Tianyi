# Midjourney v6 LoRA

The A100 benchmark uses the released `mj6-10.safetensors` adapter on the Stable Diffusion v1.5 EMA-only checkpoint with the OpenAI CLIP ViT-L/14 text encoder. It generates 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Model release](https://huggingface.co/Kvikontent/midjourney-v6/tree/38a49dbcb0035d58fa653dedcd3d654a910261e2) · [Generation settings](config.json)

```bash
bash tianyi/models/midjourney_v6_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_v6_lora/bench.png
```

Run all 100 GenEval prompts from the repository root. With OpenAI CLIP, A100 scored **0.5875** on GenEval. The detector accepted 74 of 80 single-object prompts and 5 of 20 two-object prompts. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model midjourney_v6_lora
```

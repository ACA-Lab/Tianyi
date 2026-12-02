# Midjourney v6 LoRA

The archived A100 benchmark used the released `mj6-10.safetensors` adapter on the Stable Diffusion v1.5 EMA-only checkpoint with a separate CLIP text encoder. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Model release](https://huggingface.co/Kvikontent/midjourney-v6/tree/38a49dbcb0035d58fa653dedcd3d654a910261e2) · [Generation settings](config.json)

```bash
bash tianyi/models/midjourney_v6_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_v6_lora/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.575**, with 76 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model midjourney_v6_lora
```

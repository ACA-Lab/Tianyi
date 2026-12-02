# 360 Diffusion LoRA

The archived A100 run used the released 360 Diffusion adapter on the Stable Diffusion v1.5 EMA-only checkpoint. The weights at the pinned Hugging Face and ModelScope revisions have identical content. GenEval used its original prompts, 512 × 512 images, 50 PNDM steps, guidance scale 7.5, CLIP skip 2 and a seeded CPU generator. [Model release](https://huggingface.co/ProGamerGov/360-Diffusion-LoRA-sd-v1-5/tree/7e572bfa4b8590327ce6afca2dd41fa054ee7025) · [Archived adapter revision](https://modelscope.cn/models/ProGamerGov/360-Diffusion-LoRA-sd-v1-5/files?Revision=e4d4bc3ebd2e70075b4b3d08095ce5e782bfb45d) · [Generation settings](config.json)

```bash
bash tianyi/models/panorama_360_diffusion_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/panorama_360_diffusion_lora/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.50625**, with 65 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model panorama_360_diffusion_lora
```

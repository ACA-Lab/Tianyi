# Trinart Stable Diffusion v2

The archived A100 run loaded the released UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/naclbit/trinart_stable_diffusion_v2/tree/c32b10d4fab64b128794856d123675be761193b4) · [Generation settings](config.json)

```bash
bash tianyi/models/trinart_stable_diffusion_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_stable_diffusion_v2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6125**, with 78 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model trinart_stable_diffusion_v2
```

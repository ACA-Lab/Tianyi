# Stable Diffusion v1.4 Original

The archived A100 run used the released single-file checkpoint, its VAE and a separate CLIP encoder. It produced 512 × 512 images in FP16 with 20 DPM2 ancestral steps, guidance scale 7.5 and a seeded CUDA generator. The launcher includes Lightning to read the original checkpoint metadata. [Model release](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/tree/f0bb45b49990512c454cf2c5670b0952ef2f9c71) · [Generation settings](config.json)

```bash
bash tianyi/models/sd_v1_4_original/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_v1_4_original/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.70625**, with 77 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd_v1_4_original
```

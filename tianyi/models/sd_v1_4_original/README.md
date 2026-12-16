# Stable Diffusion v1.4 Original

The launcher uses the original single-file checkpoint with its embedded
CLIP, U-Net and VAE. It generates 512 × 512 images in FP16 using 50 PLMS
steps, guidance 7.5 and a seeded GPU generator.
[Model release](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/tree/f0bb45b49990512c454cf2c5670b0952ef2f9c71) · [CompVis sampling example](https://github.com/CompVis/stable-diffusion#reference-sampling-script) · [Generation settings](config.json)

```bash
bash tianyi/models/sd_v1_4_original/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_v1_4_original/bench.png
```

Run all 100 GenEval prompts from the repository root. The A100 run
with these settings scored **0.6500**, with 80/80 single-object and
6/20 two-object prompts correct.
[GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd_v1_4_original
```

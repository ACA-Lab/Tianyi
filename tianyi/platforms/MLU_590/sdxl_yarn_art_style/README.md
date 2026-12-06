# SDXL Yarn Art Style on MLU590

Yarn Art Style is an SDXL LoRA for images with the look of hand-knit yarn. The runner applies the adapter at scale 1.0 to SDXL 1.0 in FP16. It generates 512 × 512 images with 50 Euler steps, guidance 7.5 and CPU-seeded noise. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LoRA](https://huggingface.co/Norod78/SDXL-YarnArtStyle-LoRA/blob/8432348c36eb709d29f2a79520c64245ef371085/SDXL_Yarn_Art_Style.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/sdxl_yarn_art_style/sample.png`.

```sh
bash tianyi/platforms/MLU_590/sdxl_yarn_art_style/run.sh \
  --prompt 'yarn art style, a lighthouse by the sea' --seed 42 --output /outputs/sdxl_yarn_art_style/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.75000**, with 80/80 and 10/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_yarn_art_style
```

Images, detector results and `geneval_metrics.json` go to `outputs/sdxl_yarn_art_style/geneval100-mlu590/`.

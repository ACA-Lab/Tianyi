# Archer Diffusion on MLU590

This Stable Diffusion fine-tune produces stylized illustrations. Use `archer style` in a prompt to select the published style. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/archer-diffusion/tree/e8c782c846f95297d8dc73f08d3a38f3bdd11caf)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/archer_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/archer_diffusion/run.sh \
  --prompt 'a detective waiting at an empty train station, archer style' --seed 42 --output /outputs/archer_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.71250**, with 78/80 and 9/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model archer_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/archer_diffusion/geneval100-mlu590/`.

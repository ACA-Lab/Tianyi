# Arcane Diffusion on MLU590

This Stable Diffusion fine-tune produces painterly animated illustrations. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 LMS steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/Arcane-Diffusion/tree/c7d9af168e4885816a62e50f2c5dfb38419f0cb3)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/arcane_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/arcane_diffusion/run.sh \
  --prompt 'a lantern-lit alley after a storm, arcane style' --seed 42 --output /outputs/arcane_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.59375**, with 75/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model arcane_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/arcane_diffusion/geneval100-mlu590/`.

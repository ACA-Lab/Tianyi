# Elden Ring Diffusion on MLU590

This Stable Diffusion fine-tune produces dark fantasy illustrations. Use `elden ring style` in a prompt to select the published style. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/elden-ring-diffusion/tree/9a62d6f236829197d4aa9f314c7e488cbe3531d1)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/elden_ring_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/elden_ring_diffusion/run.sh \
  --prompt 'an ancient watchtower in a storm, elden ring style' --seed 42 --output /outputs/elden_ring_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.65625**, with 77/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model elden_ring_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/elden_ring_diffusion/geneval100-mlu590/`.

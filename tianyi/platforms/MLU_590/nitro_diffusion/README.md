# Nitro Diffusion on MLU590

This Stable Diffusion fine-tune uses three illustration styles that can be combined in a single prompt. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/Nitro-Diffusion/tree/a1989789e6ce4b4a7dc5c10e026581e8cf1d27d9)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/nitro_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/nitro_diffusion/run.sh \
  --prompt 'a lantern-lit market, arcane style' --seed 42 --output /outputs/nitro_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.61250**, with 78/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nitro_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/nitro_diffusion/geneval100-mlu590/`.

# Robo Diffusion 2 Base on MLU590

Robo Diffusion 2 Base generates robots and science-fiction illustrations from text. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nousr/robo-diffusion-2-base/tree/5ecf5c9f4d7c650dc9092114405d462336ca1112)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/robo_diffusion_2_base/sample.png`.

```sh
bash tianyi/platforms/MLU_590/robo_diffusion_2_base/run.sh \
  --prompt 'a small repair robot in a flooded workshop' --seed 42 --output /outputs/robo_diffusion_2_base/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.66875**, with 79/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model robo_diffusion_2_base
```

Images, detector results and `geneval_metrics.json` go to `outputs/robo_diffusion_2_base/geneval100-mlu590/`.

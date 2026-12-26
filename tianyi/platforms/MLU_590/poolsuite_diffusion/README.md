# Poolsuite Diffusion on MLU590

Poolsuite Diffusion is a Stable Diffusion fine-tune for retro travel and resort imagery. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/prompthero/poolsuite-diffusion/tree/a4f4364c58fb60852c265a67b3f16786be86bed7)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/poolsuite_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/poolsuite_diffusion/run.sh \
  --prompt 'a sunlit hotel pool with striped umbrellas' --seed 42 --output /outputs/poolsuite_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.68125**, with 77/80 and 8/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model poolsuite_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/poolsuite_diffusion/geneval100-mlu590/`.

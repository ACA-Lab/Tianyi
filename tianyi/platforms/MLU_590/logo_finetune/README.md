# Stable Diffusion Logo Fine-Tune on MLU590

This Stable Diffusion checkpoint was fine-tuned on logo images. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nicky007/stable-diffusion-logo-fine-tuned/tree/b1ca5cc7fa85f2b4acb6f31650bcb1729ff73a64)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/logo_finetune/sample.png`.

```sh
bash tianyi/platforms/MLU_590/logo_finetune/run.sh \
  --prompt 'a blue lighthouse logo on a white background' --seed 42 --output /outputs/logo_finetune/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.64375**, with 75/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model logo_finetune
```

Images, detector results and `geneval_metrics.json` go to `outputs/logo_finetune/geneval100-mlu590/`.

# PaperCutCraft v1 on MLU590

PaperCutCraft v1 is a Stable Diffusion fine-tune for layered paper and craft illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 DDIM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/OlafII/papercutcraft-v1/tree/b17b76ceeba7c73dea8b92ee3e457bdda916532f)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/papercutcraft_v1/sample.png`.

```sh
bash tianyi/platforms/MLU_590/papercutcraft_v1/run.sh \
  --prompt 'a paper cut illustration of a boat beneath a bridge' --seed 42 --output /outputs/papercutcraft_v1/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.69375**, with 79/80 and 8/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model papercutcraft_v1
```

Images, detector results and `geneval_metrics.json` go to `outputs/papercutcraft_v1/geneval100-mlu590/`.

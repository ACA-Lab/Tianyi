# Fantassified Icons v2 on MLU590

This Stable Diffusion merge generates illustrated fantasy icons. The runner loads the merged checkpoint in FP16 using the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/proximasanfinetuning/fantassified_icons_v2/blob/0e24eb05fe95b9acdff7cd1a16a2cd6928646d12/fantassified_icons_v2.ckpt) · [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/fantassified_icons_v2/sample.png`.

```sh
bash tianyi/platforms/MLU_590/fantassified_icons_v2/run.sh \
  --prompt 'a fantasy inventory icon of a brass telescope' --seed 42 --output /outputs/fantassified_icons_v2/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.44375**, with 67/80 and 1/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fantassified_icons_v2
```

Images, detector results and `geneval_metrics.json` go to `outputs/fantassified_icons_v2/geneval100-mlu590/`.

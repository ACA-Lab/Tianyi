# Raena Qwen-Image on MLU590

Raena is a Qwen-Image LoRA for anime illustrations. The shared MLU590 image downloads the BF16 base and the author's Diffusers adapter from Hugging Face. The runner applies the adapter at scale 1.0 and generates 512 × 512 images with 50 denoising steps. [Base weights](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Adapter](https://huggingface.co/Raelina/Raena-Qwen-Image/tree/77225b21fcf208d88ab47254361c754947d7c637)

## Inference

Run from the repository root. Start the prompt with `Anime illustration of` for the style shown on the model card. The example writes to `outputs/raena_qwen_image/sample.png` with the default output mount.

```sh
bash tianyi/platforms/MLU_590/raena_qwen_image/run.sh \
  --prompt 'Anime illustration of a cyclist passing a flower shop in the rain' \
  --seed 42 --output /outputs/raena_qwen_image/sample.png
```

## Evaluation

GenEval uses the published prompts and CPU seeds starting at 42. The archived MLU590 run accepted 78/80 single-object and 19/20 two-object images, for a score of **0.96250**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model raena_qwen_image
```

Images and `geneval_metrics.json` are saved under `outputs/raena_qwen_image/geneval100-mlu590/`.

# AmbientMix on MLU590

AmbientMix is a Stable Diffusion merge for anime-style lighting and backgrounds. The runner loads the merged checkpoint in FP16 using the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/OedoSoldier/ambientmix/blob/5d9b3c9b7e015133f37666e9ab516be16a3b3681/ambientmix-half.safetensors) · [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/ambientmix/sample.png`.

```sh
bash tianyi/platforms/MLU_590/ambientmix/run.sh \
  --prompt 'a rain-soaked street at dusk' --seed 42 --output /outputs/ambientmix/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.70000**, with 76/80 and 9/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ambientmix
```

Images, detector results and `geneval_metrics.json` go to `outputs/ambientmix/geneval100-mlu590/`.

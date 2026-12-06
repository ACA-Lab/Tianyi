# Basil Mix on MLU590

Basil Mix is a merged Stable Diffusion model for stylized portraits and illustrations. The MLU runner loads the merged checkpoint in FP16 with the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/nuigurumi/basil_mix/blob/f2f4a8eb662416f9242e46d6df988157b04c9b7b/basil%20mix.ckpt) · [Base configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/basil_mix/sample.png`.

```sh
bash tianyi/platforms/MLU_590/basil_mix/run.sh \
  --prompt 'a portrait of a violinist standing by a window' --seed 42 --output /outputs/basil_mix/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.73750**, with 78/80 and 10/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model basil_mix
```

Images, detector results and `geneval_metrics.json` go to `outputs/basil_mix/geneval100-mlu590/`.

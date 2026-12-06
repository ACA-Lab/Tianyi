# Anything F222 Elysium on MLU590

Anything F222 Elysium is an anime-oriented Stable Diffusion merge published in Anything Mix. The MLU runner loads the merged checkpoint in FP16 with the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/NUROISEA/anything-mix/blob/51922d3ab66fa195877d4caba8a0bdcec955996a/anything-f222-15-elysiumv2-10.ckpt) · [Base configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/anything_f222_elysium/sample.png`.

```sh
bash tianyi/platforms/MLU_590/anything_f222_elysium/run.sh \
  --prompt 'an anime illustration of a bicycle outside a bookshop' --seed 42 --output /outputs/anything_f222_elysium/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.71250**, with 78/80 and 9/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anything_f222_elysium
```

Images, detector results and `geneval_metrics.json` go to `outputs/anything_f222_elysium/geneval100-mlu590/`.

# Anime Kawai Diffusion on MLU590

Anime Kawai Diffusion is a Stable Diffusion fine-tune for anime characters and illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 DEIS multistep steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/Ojimi/anime-kawai-diffusion/tree/2ed4e298263fa0cae5c0778e6aac303ad907503f)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/anime_kawai_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/anime_kawai_diffusion/run.sh \
  --prompt 'an anime illustration of a musician in a city square' --seed 42 --output /outputs/anime_kawai_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.73125**, with 77/80 and 10/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anime_kawai_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/anime_kawai_diffusion/geneval100-mlu590/`.

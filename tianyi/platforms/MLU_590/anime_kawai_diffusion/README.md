# Anime Kawai Diffusion on MLU590

[Anime Kawai Diffusion](https://huggingface.co/Ojimi/anime-kawai-diffusion/tree/2ed4e298263fa0cae5c0778e6aac303ad907503f) is an anime illustration model based on Stable Diffusion. The first run downloads the weights from Hugging Face.

## Inference

The 512 × 512 preset uses 28 DEIS steps and guidance 7.5. The text encoder and U-Net run in FP16. The VAE decodes in FP32.

```sh
bash tianyi/platforms/MLU_590/anime_kawai_diffusion/run.sh \
    --prompt 'a girl in a straw hat beside a sunflower field' --seed 42 --output /outputs/anime_kawai_diffusion/sample.png
```

## GenEval

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the [same settings](../../../models/anime_kawai_diffusion/config.json) for the first 100 prompts, with one image per prompt and seeds 42–141. The detector runs on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anime_kawai_diffusion
```

The score is saved to `outputs/anime_kawai_diffusion/geneval100-mlu590/geneval_metrics.json`.

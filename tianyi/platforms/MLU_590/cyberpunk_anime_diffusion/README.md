# Cyberpunk Anime Diffusion on MLU590

[Cyberpunk Anime Diffusion](https://huggingface.co/DGSpitzer/Cyberpunk-Anime-Diffusion/tree/2b6407002b73374e6864d3647f4eb9659bca36a9) is a Stable Diffusion checkpoint for cyberpunk-style anime illustrations. The launcher downloads the pinned components from Hugging Face and uses the A100 settings of FP16, 512 × 512 output, guidance 7.5 and CPU-seeded noise. The 50 requested PNDM steps use timestep offset 1.

## Inference

```sh
bash tianyi/platforms/MLU_590/cyberpunk_anime_diffusion/run.sh --prompt 'an anime courier in a neon-lit alley' --seed 42 --output /outputs/courier.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cyberpunk_anime_diffusion
```

The 100-prompt GenEval scores were 0.66250 on MLU590 and 0.64375 on A100.

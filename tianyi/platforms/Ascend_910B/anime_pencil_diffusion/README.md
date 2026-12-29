# Anime Pencil Diffusion on Ascend 910B

The runner downloads [Anime Pencil Diffusion](https://huggingface.co/yehiaserag/anime-pencil-diffusion/tree/3f9b86b54e092a86012df06e172f9f152c2b7edf) and generates a 512 × 512 image in 20 DDIM steps with guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/anime_pencil_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anime_pencil_diffusion
```

For noncommercial academic research.

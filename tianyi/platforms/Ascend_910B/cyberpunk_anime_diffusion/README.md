# Cyberpunk Anime Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/DGSpitzer/Cyberpunk-Anime-Diffusion) and [A100 settings](../../../models/cyberpunk_anime_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cyberpunk_anime_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberpunk_anime_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cyberpunk_anime_diffusion
```

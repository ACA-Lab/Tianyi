# Ligne Claire Anime Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/breakcore2/ligne_claire_anime_diffusion) and [A100 settings](../../../models/ligne_claire_anime_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ligne_claire_anime_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ligne_claire_anime_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ligne_claire_anime_diffusion
```

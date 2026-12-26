# GTA5 Artwork Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/ItsJayQz/GTA5_Artwork_Diffusion) and [A100 settings](../../../models/gta5_artwork_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/gta5_artwork_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/gta5_artwork_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model gta5_artwork_diffusion
```

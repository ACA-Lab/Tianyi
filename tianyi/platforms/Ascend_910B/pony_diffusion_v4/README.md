# Pony Diffusion v4 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/AstraliteHeart/pony-diffusion-v4) and [A100 settings](../../../models/pony_diffusion_v4/config.json).

```bash
bash tianyi/platforms/Ascend_910B/pony_diffusion_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pony_diffusion_v4/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pony_diffusion_v4
```

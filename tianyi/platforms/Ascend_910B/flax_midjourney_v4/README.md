# Flax Midjourney v4 on Ascend 910B

Run 50 PNDM steps at 512 × 512 with the [Hugging Face checkpoint](https://huggingface.co/flax/midjourney-v4-diffusion) and [A100 settings](../../../models/flax_midjourney_v4/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flax_midjourney_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flax_midjourney_v4/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flax_midjourney_v4
```

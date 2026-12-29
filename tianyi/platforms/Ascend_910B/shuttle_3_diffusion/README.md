# Shuttle 3 Diffusion on Ascend 910B

The first run downloads [Shuttle 3](https://huggingface.co/shuttleai/shuttle-3-diffusion) from Hugging Face. The [A100 settings](../../../models/shuttle_3_diffusion/config.json) use four steps at 1024 × 1024 with guidance 3.5.

```bash
bash tianyi/platforms/Ascend_910B/shuttle_3_diffusion/run.sh \
    --prompt 'a weathered wooden bench in a snowy park' --seed 42 --output /outputs/shuttle_3.png
```

Generate images for the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score them on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shuttle_3_diffusion
```

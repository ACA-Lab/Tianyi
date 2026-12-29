# Shuttle 3 Diffusion Q8_0 on Ascend 910B

The first run downloads [Shuttle 3](https://huggingface.co/shuttleai/shuttle-3-diffusion) and its [Q8_0 transformer](https://huggingface.co/shuttleai/shuttle-3-diffusion-GGUF). The [A100 settings](../../../models/shuttle_3_diffusion_q8_0/config.json) use four steps at 1024 × 1024 with guidance 3.5 and CPU offload.

```bash
bash tianyi/platforms/Ascend_910B/shuttle_3_diffusion_q8_0/run.sh \
    --prompt 'a weathered wooden bench in a snowy park' --seed 42 --output /outputs/shuttle_q8.png
```

Generate images for the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score them on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shuttle_3_diffusion_q8_0
```

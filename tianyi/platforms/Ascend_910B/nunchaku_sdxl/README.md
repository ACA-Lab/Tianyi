# Nunchaku SDXL INT4 on Ascend 910B

The runner downloads the [INT4 UNet](https://huggingface.co/nunchaku-ai/nunchaku-sdxl) and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) from Hugging Face.

```bash
tianyi/platforms/Ascend_910B/nunchaku_sdxl/run.sh \
    --prompt "A red bicycle by a stone wall" --seed 42 --output /outputs/bicycle.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nunchaku_sdxl
```

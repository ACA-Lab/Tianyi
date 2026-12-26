# Hyper-SD 8-step CFG LoRA (SDXL) on Ascend 910B

Use the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/ByteDance/Hyper-SD) with the [A100 settings](../../../models/hyper_sdxl_8step_cfg/config.json).

```bash
bash tianyi/platforms/Ascend_910B/hyper_sdxl_8step_cfg/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hyper_sdxl_8step_cfg/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model hyper_sdxl_8step_cfg
```

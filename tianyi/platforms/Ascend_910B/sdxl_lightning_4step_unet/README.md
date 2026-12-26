# SDXL-Lightning 4-Step UNet on Ascend 910B

Use the [checkpoint](https://huggingface.co/ByteDance/SDXL-Lightning) with the [A100 settings](../../../models/sdxl_lightning_4step_unet/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sdxl_lightning_4step_unet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_lightning_4step_unet/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxl_lightning_4step_unet
```

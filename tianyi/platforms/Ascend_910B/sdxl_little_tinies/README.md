# SDXL Little Tinies on Ascend 910B

Use the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/alvdansen/littletinies) with the [A100 settings](../../../models/sdxl_little_tinies/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sdxl_little_tinies/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_little_tinies/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxl_little_tinies
```

# Stable Diffusion v1.4 Original on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original) and [A100 settings](../../../models/sd_v1_4_original/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_v1_4_original/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_v1_4_original/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sd_v1_4_original
```

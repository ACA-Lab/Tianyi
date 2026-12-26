# Diffusion-DPO SD1.5 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [DPO UNet](https://huggingface.co/mhdang/dpo-sd1.5-text2image-v1), and [A100 settings](../../../models/dpo_sd15_text2image_v1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dpo_sd15_text2image_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo_sd15_text2image_v1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dpo_sd15_text2image_v1
```

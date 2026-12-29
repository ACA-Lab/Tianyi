# Emoji Diffusion on Ascend 910B

The runner downloads [Emoji Diffusion](https://huggingface.co/valhalla/emoji-diffusion) from Hugging Face and generates 512 × 512 images with the PNDM scheduler.

```bash
bash tianyi/platforms/Ascend_910B/emoji_diffusion/run.sh --prompt 'a smiling sun emoji' --seed 42 --output /outputs/emoji_diffusion/sun.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model emoji_diffusion
```

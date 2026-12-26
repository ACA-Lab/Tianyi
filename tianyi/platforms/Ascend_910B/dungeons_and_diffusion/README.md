# Dungeons-and-Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/0xJustin/Dungeons-and-Diffusion) and [A100 settings](../../../models/dungeons_and_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dungeons_and_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dungeons_and_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dungeons_and_diffusion
```

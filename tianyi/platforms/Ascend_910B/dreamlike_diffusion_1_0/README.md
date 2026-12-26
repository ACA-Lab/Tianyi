# Dreamlike Diffusion 1.0 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/dreamlike-art/dreamlike-diffusion-1.0) and [A100 settings](../../../models/dreamlike_diffusion_1_0/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dreamlike_diffusion_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamlike_diffusion_1_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamlike_diffusion_1_0
```

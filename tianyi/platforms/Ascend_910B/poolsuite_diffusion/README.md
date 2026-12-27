# Poolsuite Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/prompthero/poolsuite-diffusion) and [A100 settings](../../../models/poolsuite_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/poolsuite_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/poolsuite_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model poolsuite_diffusion
```

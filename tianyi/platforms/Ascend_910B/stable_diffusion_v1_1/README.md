# Stable Diffusion v1.1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/CompVis/stable-diffusion-v1-1) and [A100 settings](../../../models/stable_diffusion_v1_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/stable_diffusion_v1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_v1_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model stable_diffusion_v1_1
```

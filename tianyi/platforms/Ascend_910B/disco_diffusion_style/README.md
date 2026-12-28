# Disco Diffusion Style on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/sd-dreambooth-library/disco-diffusion-style) and [A100 settings](../../../models/disco_diffusion_style/config.json).

```bash
bash tianyi/platforms/Ascend_910B/disco_diffusion_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/disco_diffusion_style/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model disco_diffusion_style
```

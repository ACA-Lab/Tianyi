# Mitsua Diffusion One on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Mitsua/mitsua-diffusion-one) and [A100 settings](../../../models/mitsua_diffusion_one/config.json).

```bash
bash tianyi/platforms/Ascend_910B/mitsua_diffusion_one/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mitsua_diffusion_one/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model mitsua_diffusion_one
```

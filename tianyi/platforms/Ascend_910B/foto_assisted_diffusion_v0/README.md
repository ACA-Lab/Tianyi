# Foto Assisted Diffusion v0 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Dunkindont/Foto-Assisted-Diffusion-FAD_V0) and [A100 settings](../../../models/foto_assisted_diffusion_v0/config.json).

```bash
bash tianyi/platforms/Ascend_910B/foto_assisted_diffusion_v0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/foto_assisted_diffusion_v0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model foto_assisted_diffusion_v0
```

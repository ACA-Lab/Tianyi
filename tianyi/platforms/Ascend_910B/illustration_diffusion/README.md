# Illustration Diffusion on Ascend 910B

[Illustration Diffusion](https://huggingface.co/ogkalu/Illustration-Diffusion) uses the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [CLIP weights](https://huggingface.co/unsloth/FLUX.1-schnell).

```bash
bash tianyi/platforms/Ascend_910B/illustration_diffusion/run.sh --prompt 'A fox reading a book under a tree' --seed 42 --output /outputs/illustration_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model illustration_diffusion
```

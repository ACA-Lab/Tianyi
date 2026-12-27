# Elden Ring Diffusion on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/nitrosocke/elden-ring-diffusion) and generates a 512 × 512 image with the [A100 settings](../../../models/elden_ring_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/elden_ring_diffusion/run.sh --prompt 'A ruined tower above a misty valley' --seed 42 --output /outputs/elden_ring_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model elden_ring_diffusion
```

# Illustrij v17

Generate a 768 × 768 image on one A100 using the Illustrij v17 checkpoint published in Tenofas/ComfyUI.

```sh
bash tianyi/models/illustrij_v17/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/illustrij_v17/bench.png
```

The ComfyUI graph uses 20 Euler steps, the normal scheduler, CFG 8, denoise 1 and the negative prompt `worst quality, blurry, deformed`. The checkpoint supplies the diffusion model, text encoder and VAE. [Published checkpoint](https://huggingface.co/Tenofas/ComfyUI/blob/1df93950728143f9c270441e827869c1a6765eb5/checkpoints/illustrij_v17.safetensors) · [Workflow](workflow.json)

Run the full GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model illustrij_v17
```

The archived detector marked 75/80 single-object and 14/20 two-object images correct, for a mean category accuracy of **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)

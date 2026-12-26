# Illustrij v17 on MLU590

Illustrij v17 is a text-to-image checkpoint published in [Tenofas/ComfyUI](https://huggingface.co/Tenofas/ComfyUI/blob/1df93950728143f9c270441e827869c1a6765eb5/checkpoints/illustrij_v17.safetensors). The port shares the [A100 workflow](../../../models/illustrij_v17/workflow.json), which generates a 768 × 768 image with 20 Euler steps, the normal scheduler and CFG 8. The diffusion model and text encoder run in FP16 and the VAE runs in BF16.

Generate one image from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/illustrij_v17/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/illustrij_v17/bench.png
```

Run GenEval on the first 100 prompts with seeds 42–141. Scoring uses the shared CPU detector.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model illustrij_v17
```

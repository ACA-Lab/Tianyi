# Illustrij v17 on MetaX C500

Illustrij v17 is an SDXL checkpoint for illustrations from text prompts. Both
platforms use the same checkpoint, 768 × 768 resolution, 20 Euler steps and
guidance 8. On C500 one U-Net downsampling convolution calculates in FP32 and
casts its result back to FP16. [Checkpoint](https://huggingface.co/Tenofas/ComfyUI/blob/1df93950728143f9c270441e827869c1a6765eb5/checkpoints/illustrij_v17.safetensors)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the pinned checkpoint on first use.

```sh
bash tianyi/platforms/MUXI_C500/illustrij_v17/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the same 100 captions and CPU-generated seeds as A100. The C500
acceptance score was **0.79375**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrij_v17
```

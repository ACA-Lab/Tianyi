# Fluxteus v1 on MetaX C500

Fluxteus v1 generates images from text using a single FLUX checkpoint
with its transformer, text encoders and VAE. The shared ComfyUI workflow
loads the transformer and text encoders for BF16 inference and offloads
the sampling models before VAE decoding. It uses 1024 × 1024, 50 Euler
steps with the simple schedule, CFG 1, FLUX guidance 3.5 and a CPU seed.
[Model weights](https://huggingface.co/dataautogpt3/FluxteusV1/tree/691a55627d8e0172572e1959006bd54bb0bb75a3)

Run from the repository root with the shared C500 image. The first run
downloads the pinned checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/fluxteus_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/fluxteus.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.82500 on A100 and 0.85625 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluxteus_v1
```

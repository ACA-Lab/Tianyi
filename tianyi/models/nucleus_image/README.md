# Nucleus-Image

The A100 run generated 1024 × 1024 images in BF16 using the mixture-of-experts transformer, Qwen3-VL text encoder and Qwen image VAE. It used 50 flow-matching Euler steps, guidance scale 4, a CUDA generator, text KV caching and model CPU offload. The Torch 2.6 route evaluates the two expert projections with batched matrix multiplication. [Model release](https://huggingface.co/NucleusAI/Nucleus-Image/tree/5e963db4fd0a65c7e4faf53ca2d4eca567c4dcfa) · [Diffusers implementation](https://github.com/huggingface/diffusers/blob/1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458/src/diffusers/models/transformers/transformer_nucleusmoe_image.py) · [Generation settings](config.json)

```bash
bash tianyi/models/nucleus_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nucleus_image/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.975**, with 80 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model nucleus_image
```

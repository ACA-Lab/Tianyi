# Nunchaku Qwen-Image INT4 R32 on MLU590

Nunchaku packs the Qwen-Image transformer into INT4 weights with rank-32 corrections. This port keeps the group-64 activation quantization on MLU590 and uses the BF16 text encoder and VAE. It generates 1664 × 928 images in 50 steps, with true CFG 4, a single-space negative prompt and a CPU seed generator. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image/tree/4d9f4f667ea571ab172e0ee29ac2c27b82a41a6b) · [Base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)

```sh
bash tianyi/platforms/MLU_590/nunchaku_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nunchaku_qwen_image/bench.png
```

Both platforms scored **1.0** on the same 100 GenEval prompts. The MLU entry generates the images and uses the CPU GenEval scorer. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nunchaku_qwen_image
```

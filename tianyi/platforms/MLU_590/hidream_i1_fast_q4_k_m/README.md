# HiDream-I1 Fast Q4_K_M on MLU590

HiDream-I1 Fast is a text-to-image model. This entry uses city96’s Q4_K_M transformer with four GGUF text encoders and a GGUF VAE. The shared A100 workflow generates 1024 × 1024 images with 16 Euler steps, the simple schedule, shift 3 and CFG 1. The weights download from Hugging Face. The MLU590 run used a single 80 GiB card. [Checkpoint](https://huggingface.co/city96/HiDream-I1-Fast-gguf/tree/35b44ecb8a958abfa3f6b17f28d8a094f133eb57)

```sh
bash tianyi/platforms/MLU_590/hidream_i1_fast_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_fast/bench.png
```

The 100-image GenEval run scored **0.99375** on MLU590 and **0.975** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_i1_fast_q4_k_m
```

# HiDream-I1 Full Q4_K_M on MLU590

HiDream-I1 Full is a text-to-image model. The shared workflow uses city96’s Q4_K_M transformer, four GGUF text encoders and a GGUF VAE from Hugging Face. It generates 1024 × 1024 images with 50 UniPC steps, the simple schedule, shift 3 and CFG 5. On MLU590, the sampler solves its small coefficient systems on CPU and denoises on the card. [Checkpoint](https://huggingface.co/city96/HiDream-I1-Full-gguf/tree/12e1d50fee542ede30c0b640bc1b0594231e8e15)

```sh
bash tianyi/platforms/MLU_590/hidream_i1_full_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_full/bench.png
```

The 100-image GenEval run scored **0.95** on MLU590 and **0.975** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_i1_full_q4_k_m
```

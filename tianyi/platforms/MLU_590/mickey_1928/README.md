# Mickey 1928 on MLU590

[Mickey 1928](https://huggingface.co/Pclanglais/Mickey-1928/tree/e4700b8de64b68371bf3f6b2cf408ddcd32d8d01) adds a monochrome cartoon style to [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b). It uses LoRA strength 1, 50 Euler steps and guidance 7.5. The UNet runs in FP16 and the VAE decodes in FP32.

## Inference

The first run downloads the weights from Hugging Face. Run from the repository root to generate a 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/mickey_1928/run.sh --prompt 'A sailboat in a harbor' --seed 42 --output /outputs/example.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts and CPU seeds 42–594. The score averages the accuracies of the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mickey_1928 --full
```

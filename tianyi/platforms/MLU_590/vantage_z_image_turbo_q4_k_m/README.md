# Vantage Z-Image-Turbo Q4_K_M on MLU590

Vantage’s Q4_K_M transformer uses the original Z-Image-Turbo text encoder, scheduler and VAE. The loader dequantizes the linear weights once to BF16 before inference with model CPU offload. It generates 1024 × 1024 images with nine FlowMatch Euler steps and guidance 0 on one MLU590. [Checkpoint](https://huggingface.co/vantagewithai/Z-Image-Turbo-GGUF/tree/7702bb9a83c24f98204f449ead8858b7afab63c3) · [Sampling settings](../../../models/vantage_z_image_turbo_q4_k_m/config.json)

```sh
bash tianyi/platforms/MLU_590/vantage_z_image_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vantage_z_image_turbo_q4_k_m/bench.png
```

The 100-prompt GenEval retest with matmul TF32 disabled scored **0.950**, matching A100. The command generates images on MLU590 and scores them on CPU. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model vantage_z_image_turbo_q4_k_m
```

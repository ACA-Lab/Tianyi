# Vantage Z-Image-Turbo Q4_K_M

Use the author’s Q4_K_M GGUF transformer with the BF16 text encoder and VAE from Z-Image-Turbo. The archived run used model CPU offload on one A100, 1024 × 1024 images, 9 steps, guidance 0 and a CUDA generator. [Model](https://huggingface.co/vantagewithai/Z-Image-Turbo-GGUF/tree/7702bb9a83c24f98204f449ead8858b7afab63c3) · [Configuration](config.json)

```sh
bash tianyi/models/vantage_z_image_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vantage_z_image_turbo_q4_k_m/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model vantage_z_image_turbo_q4_k_m
```

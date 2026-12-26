# Z-Image De-Turbo on MLU590

Z-Image De-Turbo replaces the Z-Image-Turbo transformer and reuses its text encoder, tokenizer, VAE, and scheduler. The GenEval configuration uses 512 × 512 images, 24 steps, and guidance 2.5. Inference runs in BF16 on one MLU590. The pipeline offloads weights between stages and computes complex rotary embeddings on CPU. [Hugging Face](https://huggingface.co/ostris/Z-Image-De-Turbo/tree/9da355082d6374634080361054e712a08cc54af1) · [Configuration](../../../models/z_image_de_turbo/config.json)

```sh
bash tianyi/platforms/MLU_590/z_image_de_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_de_turbo/bench.png
```

The 100-prompt GenEval run scored **0.950** on both MLU590 and A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_de_turbo
```

# HunyuanVideo HeyGen-6

This rank-32 Musubi adapter targets 320 linear layers in HunyuanVideo. Each update uses its stored alpha of 1, scaled by 1/32. The transformer and VAE come from Tencent; the FastHunyuan repository hosts the matching text encoders. [Adapter](https://huggingface.co/lucataco/hunyuan-musubi-lora-heygen-6/tree/c4b0a91637b7a3abf47d825f125425541667ffb1) · [Base model](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d) · [Text encoders](https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2)

```sh
bash tianyi/models/hunyuan_musubi_heygen_6/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuan_musubi_heygen_6/sample.mp4
```

Run `M001206-heygen-vbench15-20261124` generated 15 clips on one A100 with CPU offload, 30 sampling steps and embedded guidance 6. Each clip had 33 frames at 512 × 320 and 24 fps. All clips decoded. The 16-dimension VBench proxy averaged **0.5944023671600333**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_musubi_heygen_6
```

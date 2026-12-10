# SeedVR2 3B image restoration

The 3B checkpoint restores images with one diffusion step, the official video VAE and the released text embeddings. The A100 path uses native PyTorch normalization and scaled dot-product attention. The DiT retains its float32 weights during BF16 autocast. [Model weights](https://huggingface.co/ByteDance-Seed/SeedVR2-3B/tree/37255ff8cccfb01071b87f635a5948ca8d53117c) · [SeedVR2 source](https://github.com/ByteDance-Seed/SeedVR/tree/e4de8c24441a67e1b7df56abea10645059bb1185)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/seedvr2_3b/run.sh --image /workspace/tianyi/models/seedvr2_3b/bench-128.png --output /outputs/restored.png --seed 42
python3 evaluation/div2k_seedvr/evaluate.py --model seedvr2_3b
```

The recorded run evaluated 100 paired DIV2K crops in two independent single-A100 shards. Mean RGB PSNR was **23.248263 dB** and mean RGB SSIM was **0.577028**. [Evaluation](../../../evaluation/div2k_seedvr/README.md)

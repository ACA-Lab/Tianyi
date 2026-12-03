# FACM stage 2, 100 epochs

Generate a 256 × 256 image with the 100-epoch EMA checkpoint, the two-step consistency sampler and the released VA-VAE. The sampler uses CFG 1 and a lower guidance bound of 0.125. Decoding uses the released per-channel latent statistics. [Model weights and statistics](https://huggingface.co/Peterande/FACM/tree/b7b5fee6d3f43347883d0fe6f9f357e3068375b8) · [FACM sampler](https://github.com/ali-vilab/FACM/tree/8d80d4c65101f814095984a91329ce4aa37be79b)

```sh
bash tianyi/models/facm_stage2/run.sh --class-labels 207 --seed 42 --output-dir /outputs/facm_stage2
python3 evaluation/imagenet_class_fid/evaluate.py --model facm_stage2
```

The recorded single-A100 run used FP32 weights and TF32 matrix multiplication. Across 100 ImageNet classes it obtained FID **174.930886** and KID **0.00430808** against 100 validation photographs. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)

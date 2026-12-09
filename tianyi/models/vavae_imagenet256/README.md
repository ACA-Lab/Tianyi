# VA-VAE ImageNet 256

Put a 256 × 256 input at `input.png` in the repository root, then run:

```bash
bash tianyi/models/vavae_imagenet256/run.sh --image /workspace/docs/examples/castle.jpg --output /outputs/vavae.png
```

The decoder reconstructs the input from the mode of the learned posterior.
[Model weights](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2)

# VA-VAE ImageNet 256

Example input · [bench-blurred.png](bench-blurred.png)

```bash
bash tianyi/models/vavae_imagenet256/run.sh --image /workspace/tianyi/models/vavae_imagenet256/bench-blurred.png --output /outputs/vavae.png
```

The decoder reconstructs the input from the mode of the learned posterior.
[Model weights](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2)

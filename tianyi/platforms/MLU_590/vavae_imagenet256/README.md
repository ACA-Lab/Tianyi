# ImageNet VA-VAE on MLU590

VA-VAE encodes a 256 × 256 RGB image and reconstructs it from a 16 × 16 latent with 32 channels. This runner downloads the [ImageNet FP32 checkpoint](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2/tree/ad411904d4a3631e2dc81f9704ede3424f4ffa10) and uses the posterior mode for deterministic reconstruction.

Example input · [bench-blurred.png](../../../models/vavae_imagenet256/bench-blurred.png)

```sh
bash tianyi/platforms/MLU_590/vavae_imagenet256/run.sh \
  --image /workspace/tianyi/models/vavae_imagenet256/bench-blurred.png \
  --output /outputs/reconstructed.png
```

```sh
python3 evaluation/imagenet_vavae/evaluate_MLU590.py --model vavae_imagenet256
```

The [evaluation](../../../../evaluation/imagenet_vavae/README.md) downloads the fixed 100 ImageNet validation images. It reconstructs on MLU590 and uses the archived PyTorch FID CPU scoring protocol in the shared container.

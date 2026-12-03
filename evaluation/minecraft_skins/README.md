# Minecraft skin textures

```bash
python -m evaluation.clean_fid.evaluate --model mineskin_diffusion
```

The evaluation compares 100 generated textures, seeds 42–141, with rows 0–99
of the frozen dataset. RGBA textures are composited over middle gray and
resized to 299 × 299 with nearest-neighbor interpolation. TorchMetrics
computes FID and cubic KID. KID uses 100 subsets of 50 images.
[Reference data](https://huggingface.co/datasets/honvert/minecraft-skins/tree/9567ea70ef7a7c60fe4fcb12892665b599d99985)

The scores describe the selected sample. The model's training image list
is unpublished.

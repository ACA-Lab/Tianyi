# Minecraft skin textures

```bash
python -m evaluation.clean_fid.evaluate --model mineskin_diffusion
```

On C500, use the shared image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The evaluator generates the skins on C500, then scores them on CPU
and saves `metrics.json` in the output directory.

```bash
python3 -m evaluation.minecraft_skins.evaluate_MUXIC500 --output-dir outputs/mineskin_diffusion
```

The evaluation compares 100 generated textures, seeds 42–141, with rows 0–99
of the frozen dataset. RGBA textures are composited over middle gray and
resized to 299 × 299 with nearest-neighbor interpolation. TorchMetrics
computes FID and cubic KID. KID uses 100 subsets of 50 images.
[Reference data](https://huggingface.co/datasets/honvert/minecraft-skins/tree/9567ea70ef7a7c60fe4fcb12892665b599d99985)

The scores describe the selected sample. The model's training image list
is unpublished.

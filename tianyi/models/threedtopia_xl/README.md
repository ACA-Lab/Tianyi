# 3DTopia-XL

Reconstruct a textured GLB from the author's example cup on one A100:

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/threedtopia_xl/run.sh
```

The mesh is written to `outputs/threedtopia_xl/cup.glb`. To supply an image, place it in `outputs/` and pass its container path. An RGBA cutout preserves the supplied foreground. A fully opaque image uses the same full-frame treatment as the GSO evaluation.

```sh
bash tianyi/models/threedtopia_xl/run.sh --image /workspace/tianyi/models/threedtopia_xl/mug.png --seed 42 --output /outputs/threedtopia_xl/item.glb
```

The single-view model uses a DINOv2 ViT-B/14 image encoder with four register tokens and the author's FP16 DiT and VAE checkpoints. Sampling uses 25 DDIM steps, CFG 6, marching-cubes resolution 256 and a target of at most 100,000 faces during decimation. Model weights download into the shared Hugging Face and Torch caches on first use. [Author code and Apache-2.0 license](https://github.com/3DTopia/3DTopia-XL/tree/4017e5bfbaab7f73632b47311a92a434abb9d2fc) · [Model checkpoints](https://huggingface.co/3DTopia/3DTopia-XL/tree/8a348b850d36d6354a26917d531eb8f2a5633515) · [DINOv2 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth)

Run the five-object evaluation from the repository root:

```sh
python3 evaluation/gso_geometry/evaluate.py --model threedtopia_xl
```

The archived single-A100 run scored **0.13387304688387253** on the sampled symmetric vertex Chamfer-L2 proxy. Lower is better. [Dataset, scoring and per-object results](../../../evaluation/gso_geometry/README.md)

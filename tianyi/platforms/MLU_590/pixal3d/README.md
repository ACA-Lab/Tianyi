# Pixal3D on MLU590

[Pixal3D](https://huggingface.co/TencentARC/Pixal3D) turns a single foreground image into a textured GLB. Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. Put a cropped object or an image with an alpha channel in `outputs/input.png` at the repository root. The launcher mounts this directory as `/outputs`.

The runner uses the [A100 configuration](../../../models/pixal3d/config.json) to download Pixal3D from Hugging Face, DINOv3 from ModelScope and NAF from GitHub.

```sh
bash tianyi/platforms/MLU_590/pixal3d/run.sh \
  --image /outputs/input.png --output /outputs/pixal3d.glb
```

The 1024-resolution cascade runs on MLU590 with a 0.2-radian field of view. Sparse structure, shape and texture each use eight sampling steps. Low-VRAM mode keeps inactive models on the CPU. The CPU also builds the mesh search tree, packs the UV atlas and rasterizes the 4096×4096 texture coordinates.

## Google Scanned Objects

```sh
python3 evaluation/gso_pixal3d/evaluate_MLU590.py --model pixal3d
```

The [GSO evaluator](../../../../evaluation/gso_pixal3d/) downloads the 7.5 GB IBRNet render archive and the reference mesh. It generates the first registered object, Tableware Set, from view zero with seed 42. The CPU scorer samples 20,000 points per mesh and computes Chamfer-L1 after bounding-box normalization and rigid ICP. See `outputs/pixal3d/gso-mlu590/metrics.json`. This score covers one object. Training overlap is unknown.

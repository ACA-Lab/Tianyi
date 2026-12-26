# 3DTopia-XL on MetaX C500

3DTopia-XL reconstructs a textured GLB mesh from a single image. The C500 runner uses the [A100 inference script](../../../models/threedtopia_xl/infer.py) with FP16, 25 DDIM steps and guidance 6. It runs attention through PyTorch and interpolates mesh positions on the CPU for texture queries.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [3DTopia-XL](https://huggingface.co/3DTopia/3DTopia-XL) and the [DINOv2 encoder](https://github.com/facebookresearch/dinov2).

Example input · [mug.png](../../../models/threedtopia_xl/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/threedtopia_xl/run.sh \
  --image /workspace/tianyi/models/threedtopia_xl/mug.png --seed 42 \
  --output /outputs/item.glb
```

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_geometry/README.md) reconstructs five objects with seeds 42–46 and measures the distance between mesh vertices and reference points. Lower scores indicate closer agreement.

```sh
python3 -m evaluation.gso_geometry.evaluate_MUXIC500 --model threedtopia_xl
```

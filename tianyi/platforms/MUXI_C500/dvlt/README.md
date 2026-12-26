# Déjà View Looping Transformer on MetaX C500

DVLT estimates depth, 3D points and camera poses from multiple RGB views. Both platforms use the same checkpoint, BF16 autocast and the author's resize to a 504-pixel longest side. [DVLT weights](https://huggingface.co/nvidia/dvlt/tree/20f919875a00ee3ab2e840f2f31580f4652b7c5e) · [DINOv2 backbone](https://github.com/facebookresearch/dinov2)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the model and its DINOv2 initialization.

Example inputs · [kitchen-00.jpg](../../../models/dvlt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/dvlt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dvlt/run.sh \
  --images /workspace/tianyi/models/dvlt/kitchen-00.jpg \
           /workspace/tianyi/models/dvlt/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MUXIC500.py --model dvlt
```

The evaluator scores 15 public ETH3D frames. It applies the same crop to the RGB inputs and depth references and aligns depth scale across the three views of each scene. Mean AbsRel was **0.051089** on C500 and **0.050136** on A100. [Evaluation](../../../../evaluation/eth3d_scene_depth)

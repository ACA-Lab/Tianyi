# Déjà View Looping Transformer

Reconstruct depths, world points, camera-to-world poses and intrinsics from RGB images. DVLT loads its DINOv2 ViT-B/14 register backbone and its trained checkpoint, then predicts on a single A100 with BF16 autocast. [Checkpoint](https://huggingface.co/nvidia/dvlt/tree/20f919875a00ee3ab2e840f2f31580f4652b7c5e) · [Author implementation](https://github.com/nv-tlabs/dvlt/tree/f59bb18259ab446a7585c4f47731a77cfdefa426)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/dvlt/run.sh --images /workspace/tianyi/models/dvlt/kitchen-00.jpg /workspace/tianyi/models/dvlt/kitchen-08.jpg --output /outputs/scene.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model dvlt
```

The 15 ETH3D views yielded a mean scene-scale-aligned AbsRel of **0.05013636276125908**. The scorer applies DVLT’s 504-pixel resize and multiple-of-14 center crop to each reference depth map using nearest-neighbor interpolation. [ETH3D protocol](../../../evaluation/eth3d_scene_depth/README.md)

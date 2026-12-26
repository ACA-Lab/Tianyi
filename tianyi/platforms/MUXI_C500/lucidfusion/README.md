# LucidFusion on MetaX C500

LucidFusion predicts 3D coordinate maps from four masked views. The C500 path shares the A100 checkpoint, view preprocessing and FP32 coordinate-map forward pass. It uses PyTorch SDPA for the UNet and VAE. [Published weights](https://huggingface.co/heye0507/LucidFusion/tree/24de1209b45916a250971cb95b6c23198bbfbe12)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [cube-views](../../../models/lucidfusion/cube-views/)

```sh
bash tianyi/platforms/MUXI_C500/lucidfusion/run.sh \
  --views /workspace/tianyi/models/lucidfusion/cube-views --seed 42 \
  --output /outputs/pointmaps.npz
```

Evaluation estimates relative camera poses for ten GSO objects using four views each. The archived AUC@20° was 0.290787 on C500 and 0.292505 on A100. [Dataset and scoring](../../../../evaluation/lucidfusion_gso_pose/README.md)

```sh
python3 -m evaluation.lucidfusion_gso_pose.evaluate_MUXIC500
```

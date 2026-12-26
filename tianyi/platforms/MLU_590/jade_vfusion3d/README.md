# Jade Choghari VFusion3D on MLU590

This VFusion3D release uses the same checkpoint weights as Meta VFusion3D. It reconstructs a colored OBJ mesh from one RGB image, using FP32 and a 128³ grid on one MLU590. [Checkpoint and license](https://huggingface.co/jadechoghari/vfusion3d/tree/463bceac053a87999d40bfb2ce921683d680b060)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [mug.png](../../../models/jade_vfusion3d/mug.png)

```sh
tianyi/platforms/MLU_590/jade_vfusion3d/run.sh \
  --image /workspace/tianyi/models/jade_vfusion3d/mug.png --output /outputs/mesh.obj
```

```sh
python3 evaluation/gso_vfusion/evaluate_MLU590.py --model jade_vfusion3d
```

The evaluation uses the same five GSO views and reference meshes as A100. It reports mean bidirectional Chamfer-L1 after rigid ICP registration. [GSO5 evaluation](../../../../evaluation/gso_vfusion)

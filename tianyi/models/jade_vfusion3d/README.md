# Jade Choghari VFusion3D

This checkpoint has the same weights as Meta VFusion3D and uses the same 128³ mesh reconstruction on one A100. [Checkpoint](https://huggingface.co/jadechoghari/vfusion3d/tree/463bceac053a87999d40bfb2ce921683d680b060) · [Model license](https://huggingface.co/jadechoghari/vfusion3d/blob/463bceac053a87999d40bfb2ce921683d680b060/LICENSE)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/jade_vfusion3d/run.sh --image /workspace/tianyi/models/jade_vfusion3d/mug.png --output /outputs/mesh.obj
python3 evaluation/gso_vfusion/evaluate.py --model jade_vfusion3d
```

Mean symmetric Chamfer-L1 was **0.03296748785913492** on five GSO scans. [GSO5 protocol](../../../evaluation/gso_vfusion/README.md)

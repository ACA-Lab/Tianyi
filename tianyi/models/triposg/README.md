# TripoSG

Reconstruct an object from an RGBA cutout on one A100. TripoSG uses the foreground mask to crop and pad the view on white. The recorded run used FP16, 2,048 tokens, 50 steps, guidance 7, seed 42 and hierarchical marching cubes with octree depths 7 and 8. [Author source](https://github.com/VAST-AI-Research/TripoSG/tree/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c) · [Model](https://huggingface.co/VAST-AI/TripoSG/tree/2c1c516d22d58db486a058d98d31bb6177344e06)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/triposg/run.sh --image /workspace/tianyi/models/triposg/mug.png --output /outputs/object.obj
python3 evaluation/hy3d_test_object/evaluate.py --model triposg
```

The normalized symmetric Chamfer distance on the selected HY3D-Bench object was **0.022808850174937032**. [Evaluation](../../../evaluation/hy3d_test_object/README.md)

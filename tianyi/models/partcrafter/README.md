# PartCrafter

Generate three 3D object parts from one image on a single A100. The recorded run used FP16, 1,024 tokens per part, 50 steps, guidance 7, seed 2239 and the hierarchical decoder. Individual parts are saved as OBJ files next to the combined mesh. [Author source](https://github.com/wgsxm/PartCrafter/tree/3d773bf02fad51c7ab31a5615573fec93b287b30) · [Model](https://huggingface.co/wgsxm/PartCrafter/tree/69a0ffc1dad5e48e7e5ed91c0609f2b1276eb31f)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/partcrafter/run.sh --image /workspace/tianyi/models/partcrafter/mug.png --output /outputs/object.obj
python3 evaluation/hy3d_test_object/evaluate.py --model partcrafter
```

The combined surface scored **0.14267093957320087** in normalized symmetric Chamfer distance against one full-object HY3D-Bench reference. The dataset supplies a whole-object reference mesh for this test. [Evaluation](../../../evaluation/hy3d_test_object/README.md)

# TripoSG on Ascend 910B

Save a front view with a transparent background as `outputs/front.png`. The runner downloads [TripoSG](https://huggingface.co/VAST-AI/TripoSG) and exports an OBJ mesh.

```bash
bash tianyi/platforms/Ascend_910B/triposg/run.sh --image /outputs/front.png --output /outputs/object.obj
```

Measure Chamfer distance after ICP alignment on the first [HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench) test object in chunk 1263.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model triposg
```

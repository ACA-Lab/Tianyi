# TriplaneGaussian on Ascend 910B

The runner downloads [TriplaneGaussian](https://huggingface.co/VAST-AI/TriplaneGaussian) and its [dependencies](../../../models/triplanegaussian/config.json). It writes the foreground mask in `mesh.png` and the Point-E surface in `mesh.ply`.

```bash
bash tianyi/platforms/Ascend_910B/triplanegaussian/run.sh --image /workspace/tianyi/models/triplanegaussian/mug.png --output-dir /outputs/mug
python3 -m evaluation.gso_triplanegaussian.evaluate_ascend910b
```

The [GSO evaluation](../../../../evaluation/gso_triplanegaussian/) downloads ten registered objects and reports mean squared Chamfer distance after similarity ICP.

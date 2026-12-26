# TriplaneGaussian on MetaX C500

TriplaneGaussian reconstructs a 3D point cloud from one image. Point-E then
extracts a surface mesh on a 128³ grid. C500 uses the same model, foreground
preprocessing, camera distance, and mesh decoder as A100.
[Checkpoint and license](https://huggingface.co/VAST-AI/TriplaneGaussian/tree/096247f52595824ab0fa32b3beedcf686d889453)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node.

Example input · [mug.png](../../../models/triplanegaussian/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/triplanegaussian/run.sh \
  --image /workspace/tianyi/models/triplanegaussian/mug.png --seed 42 \
  --output-dir /outputs
```

Evaluation reconstructs ten registered Google Scanned Objects and reports
symmetric squared Chamfer distance after similarity ICP.
[Evaluation](../../../../evaluation/gso_triplanegaussian/README.md)

```sh
python3 -m evaluation.gso_triplanegaussian.evaluate_MUXIC500
```

# TriplaneGaussian on MLU590

[TriplaneGaussian](https://github.com/VAST-AI-Research/TriplaneGaussian) predicts
a 3D point cloud from one image. This entry uses SAM-H to segment the object
and Point-E to convert the predicted cloud into a PLY mesh.

Build the shared image.
The first run downloads the pinned TGS and DINO checkpoints and the
segmentation and SDF weights.

Example input · [mug.png](../../../models/triplanegaussian/mug.png)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/triplanegaussian/run.sh \
  --image /workspace/tianyi/models/triplanegaussian/mug.png \
  --output-dir /outputs/triplanegaussian
```

```bash
python3 evaluation/gso_triplanegaussian/evaluate_MLU590.py --model triplanegaussian
```

The evaluation uses the first ten registered Google Scanned Objects fixtures.
It reports the mean symmetric squared Chamfer distance after similarity ICP.
The aligned metrics and PLY meshes are written under
`outputs/gso_triplanegaussian`.

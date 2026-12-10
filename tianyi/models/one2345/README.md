# One-2-3-45

Generate a colored PLY from one image on an A100. Zero123-XL generates eight principal and 32 auxiliary views, and SparseNeuS exports a mesh at resolution 128. Checkpoints are downloaded from the pinned public release. [Model weights](https://huggingface.co/One-2-3-45/code) · [Upstream code](https://github.com/One-2-3-45/One-2-3-45)

Example input · [mug.png](mug.png)

```bash
bash tianyi/models/one2345/run.sh --image /workspace/tianyi/models/one2345/mug.png --output-dir /outputs/one2345
```

[GSO evaluation](../../../evaluation/one2345_gso/README.md)

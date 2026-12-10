# TriplaneGaussian

Generate a point cloud with TriplaneGaussian and extract its surface as a PLY mesh with Point-E. U2NET and SAM-H provide the foreground mask. The program downloads the public checkpoints on first use. [Model card](https://huggingface.co/VAST-AI/TriplaneGaussian) · [GSO evaluation](../../../evaluation/gso_triplanegaussian/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-triplanegaussian python -m tianyi.models.triplanegaussian.infer --image /workspace/tianyi/models/triplanegaussian/mug.png --output-dir /outputs/triplanegaussian
```

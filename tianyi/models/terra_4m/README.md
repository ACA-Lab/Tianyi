# Terra-4M

Generate 256 × 256 grayscale terrain heightmaps on one A100. This uses the
published Flax checkpoint at step 3,982,014 and its 200-step implicit
sampler. [Checkpoint](https://huggingface.co/novaia/terra-4m/tree/c432ea63b7274e117c86a7ead8aa6a9e167840af) · [Upstream inference architecture](https://github.com/novaia/ntg/blob/d103febb7a4ed6d11df3e80265439a213f341d88/models/terra.py)

```sh
bash tianyi/models/terra_4m/run.sh --seed 42 --output-dir /outputs/terrain
```

[USGS 3DEP evaluation](../../../evaluation/usgs_terrain/)

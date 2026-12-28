# Terra-4M on Ascend 910B

The runner downloads [Terra-4M](https://huggingface.co/novaia/terra-4m/tree/c432ea63b7274e117c86a7ead8aa6a9e167840af) and generates a 256 × 256 grayscale heightmap in 200 steps.

```sh
tianyi/platforms/Ascend_910B/terra_4m/run.sh --seed 42 --output-dir /outputs/terrain
python3 -m evaluation.usgs_terrain.evaluate_ascend910b
```

The evaluator downloads [five USGS 3DEP tiles](../../../../evaluation/usgs_terrain/tiles.json) and compares 100 generated heightmaps with 100 reference crops. KID was **0.21863** (A100 **0.22181**).

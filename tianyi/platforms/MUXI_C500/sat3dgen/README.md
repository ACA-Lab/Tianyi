# Sat3DGen on MetaX C500

Sat3DGen predicts a digital surface model and an RGB view from a satellite
image. The C500 launcher uses the same [published checkpoint](https://huggingface.co/qian43/Sat3DGen/tree/fa0ed75aff7f42dcd749764787c0184fcab0b12c)
and image preprocessing as A100.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [synthetic-overhead.png](../../../models/sat3dgen/synthetic-overhead.png)

```sh
tianyi/platforms/MUXI_C500/sat3dgen/run.sh \
  --image /workspace/tianyi/models/sat3dgen/synthetic-overhead.png \
  --output-dir /outputs/sat3dgen --seed 42
```

The [Seattle evaluation](../../../../evaluation/sat3dgen_dsm/README.md)
compares the predicted surface with the official DSM for one frozen VIGOR
tile. It reports aligned MAE and RMSE in meters.

```sh
python3 -m evaluation.sat3dgen_dsm.evaluate_MUXIC500
```

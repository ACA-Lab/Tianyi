# Five-object GSO geometry evaluation

```sh
python3 evaluation/gso_geometry/evaluate.py --model threedtopia_xl
```

This command downloads the IBRNet Google Scanned Objects RGB-D renderings (7.48 GB), prepares five inputs and their reference point clouds, generates one GLB per input and writes `outputs/threedtopia_xl/gso5/metrics.json`. The archive is cached at `${TORCH_HOME:-$HOME/.cache/torch}/gso/google_scanned_objects_renderings.zip`. [IBRNet dataset instructions](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) · [Official rendering archive](https://drive.google.com/open?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE)

Each model input is the first RGB view (index 0) with alpha set to 254. Each reference consists of 20,000 world-coordinate points from the five depth views listed in `fixtures.json`. For each object, up to 5,000 valid pixels per view are sampled without replacement and unprojected from millimetres using the supplied intrinsics and camera-to-world matrices. The final 20,000-point selection restarts the object's random generator at seed `20261022 + position`. The fixture records the expected RGBA pixel and point-cloud file digests. [Frozen objects and views](fixtures.json)

To score a mesh, normalize its vertices and the reference points by the center and longest extent of the reference bounding box. Sample up to 5,000 reference points and 5,000 vertices without replacement using seed `1000 + position`. For each direction, measure the mean squared nearest-neighbor distance against the full opposite set. The metric averages both directions, then weights each of the five objects equally. Lower values indicate closer geometric agreement.

| IBRNet object | Inference seed | Archived 3DTopia-XL score |
| --- | ---: | ---: |
| 06K3jXvzqIM | 42 | 0.2240851030 |
| 07VFzIVabgh | 43 | 0.0774645405 |
| 0CVcQy3RjJ6 | 44 | 0.1473048817 |
| 0F6dJwGpWZB | 45 | 0.1615320203 |
| 0JmsKlmzoCS | 46 | 0.0589786890 |
| **Mean** | | **0.13387304688387253** |

## MetaX C500

Set `MUXI_RENDER_DEVICE` as described in the [3DTopia-XL instructions](../../tianyi/platforms/MUXI_C500/threedtopia_xl/README.md). The C500 evaluator uses the same five RGB inputs, reference clouds and sampling seeds as the A100 evaluator. It caches the dataset under `$HF_HOME/.cache/torch/gso` and writes the mean and per-object scores to `outputs/threedtopia_xl/gso5-muxic500/metrics.json`.

```sh
python3 -m evaluation.gso_geometry.evaluate_MUXIC500 --model threedtopia_xl
```

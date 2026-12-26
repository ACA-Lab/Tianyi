# StdGEN on MetaX C500

[StdGEN](https://github.com/hyz317/StdGEN) reconstructs a 3D character from
a transparent front view. The C500 normalizes the pose in BF16, then generates
six views at 1024 × 576 in FP16. SLRM reconstructs the mesh on CPU and refines
it as a single object.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned C500 render node. The launcher downloads
the [StdGEN weights](https://huggingface.co/hyz317/StdGEN) on first use.

Example input · [avatar.png](../../../models/stdgen/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/stdgen/run.sh \
  --image /workspace/tianyi/models/stdgen/avatar.png --seed 43
```

The mesh is written to `outputs/stdgen/character.glb`. CPU refinement takes
longer than the two image stages.

## Evaluation

The [Broadside evaluation](../../../../evaluation/stdgen_broadside/README.md)
uses eight CC0 avatars and seeds 43 through 50. It reports the mean symmetric
Chamfer-L1 distance in meters. Lower values indicate closer surfaces.

```sh
python3 -m evaluation.stdgen_broadside.evaluate_MUXIC500
```

# CubePart on MetaX C500

CubePart splits an input GLB into named parts. C500 runs the shape encoder, the denoiser and the shape decoder in sequence on one card. It uses the same author weights, surface sampling and denoising settings as A100. [Model release](https://huggingface.co/Roblox/cubepart/tree/28431d124e77040fcaf34c0a71623ff61d35a6c0)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. Put the input mesh in the mounted output directory.

```bash
bash tianyi/platforms/MUXI_C500/cubepart/run.sh \
  --mesh /outputs/example.glb --parts "Seat" "Steering Wheel" "Frame"
```

## Evaluation

The [PartObjaverse-Tiny evaluation](../../../../evaluation/partobjaverse_cubepart/README.md) uses an initial noise tensor captured on A100 and measures Chamfer distance across seven named parts.

First [capture the initial noise on A100](../../../../evaluation/partobjaverse_cubepart/README.md#metax-c500)
and copy `a100-initial-noise.pt` into `outputs/cubepart_eval/` on the C500 host.

```sh
python3 -m evaluation.partobjaverse_cubepart.evaluate_MUXIC500
```

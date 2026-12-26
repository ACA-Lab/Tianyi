# FLUX.2 Multi-Angles LoRA v2 on MetaX C500

This adapter for FLUX.2-dev changes the camera angle of a reference photo. Its 72 camera poses cover different directions, elevations and distances.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [FLUX.2-dev terms](https://huggingface.co/black-forest-labs/FLUX.2-dev) and set `HF_TOKEN` before the first download.

Example input · [mug.png](../../../models/flux2_multi_angles_v2/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/flux2_multi_angles_v2/run.sh \
  --image /workspace/tianyi/models/flux2_multi_angles_v2/mug.png \
  --prompt 'Show the mug from the left.' \
  --seed 42 --output /outputs/result.png
```

The pipeline resizes the input to 512 × 512 and runs 20 steps with guidance 4 and adapter strength 1. It uses BF16 and sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and their editing instructions. CPU generators use seeds 42–91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_multi_angles_v2
```

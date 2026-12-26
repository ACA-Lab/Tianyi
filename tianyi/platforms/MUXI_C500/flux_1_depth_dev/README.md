# FLUX.1 Depth [dev] on MetaX C500

FLUX.1 Depth [dev] generates an RGB image from a caption and a depth map. The depth map guides the layout of the scene. The [A100 pipeline](../../../models/flux_control.py) uses BF16 with model CPU offload and draws the initial noise on the CPU.

## Inference

Request access to [FLUX.1 Depth [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev) and set `HF_TOKEN` for the download. Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

The [sampling settings](../../../models/flux_1_depth_dev/config.json) use 30 steps and guidance 10 at 512 × 512.

Example input · [room-depth-control.png](../../../models/flux_1_depth_dev/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/flux_1_depth_dev/run.sh \
  --image /workspace/tianyi/models/flux_1_depth_dev/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/flux_depth_coco/README.md) downloads ten validation images and uses Depth Anything V1 Large to prepare their depth maps. It reports the mean Spearman correlation between the source and generated depth estimates.

```sh
python3 -m evaluation.flux_depth_coco.evaluate_MUXIC500 --model flux_1_depth_dev
```

# Xinsir Canny ControlNet SDXL on MetaX C500

[Xinsir Canny ControlNet](https://huggingface.co/xinsir/controlnet-canny-sdxl-1.0)
guides SDXL with a caption and a white-on-black edge map. The shared C500
image downloads the ControlNet and SDXL Base 1.0 weights from Hugging Face.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. Run from the repository root.

Example input · [edges.png](../../../models/xinsir_canny_sdxl/edges.png)

```sh
bash tianyi/platforms/MUXI_C500/xinsir_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_canny_sdxl/edges.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/cyclist.png
```

The [A100 benchmark](../../../models/xinsir_canny_sdxl/config.json) uses
768 × 576 images, 20 DPM-Solver multistep iterations, guidance 7.5 and
control strength 1.0.

## Evaluate

The [COCO evaluation](../../../../evaluation/coco_person_control/README.md)
creates 100 edge maps from the original validation photos. It reports
CLIP caption similarity and Canny edge F1 with a one-pixel tolerance.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 --model xinsir_canny_sdxl
```

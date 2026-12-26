# Xinsir ControlNet Union SDXL on MetaX C500

ControlNet Union guides SDXL with one of six control types. This
[shared pipeline](../../../models/xinsir_union_sdxl/README.md) uses depth
mode 1. A caption and a relative depth map produce a 768 × 576 image.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned card's render node. The first run
downloads [Union][union] and [SDXL][base] from Hugging Face.

Example input · [room-depth-control.png](../../../models/xinsir_union_sdxl/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/xinsir_union_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_union_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/xinsir_union_sdxl/cyclist.png
```

## Evaluation

[Prepare the COCO depth maps](../../../../evaluation/coco_person_control/README.md)
on A100 and share the folder with C500. Both hosts use 20 DPM-Solver
Multistep steps, guidance 6.5, control strength 0.8 and CPU seeds 42–141.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model xinsir_union_sdxl --conditions-dir /path/to/conditions
```

[union]: https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/tree/801a4a3fa3d4c936f4feea95b98607bc6726f80c
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c

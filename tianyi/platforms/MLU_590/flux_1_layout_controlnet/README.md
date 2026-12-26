# FLUX.1 Layout ControlNet on MLU590

This ControlNet generates RGB images from semantic layouts and text. The launcher downloads the pinned ControlNet from Hugging Face and FLUX.1-dev from ModelScope. [ControlNet](https://huggingface.co/manycore-research/FLUX.1-Layout-ControlNet/tree/959cc24751d52088a6d70f6e9fe521c793324e6c)

## Inference

Example input · [room-layout.png](../../../models/flux_1_layout_controlnet/room-layout.png)

```sh
bash tianyi/platforms/MLU_590/flux_1_layout_controlnet/run.sh \
  --layout /workspace/tianyi/models/flux_1_layout_controlnet/room-layout.png \
  --prompt 'A modern furnished living room.' \
  --seed 42 --output /outputs/living_room.png
```

The BF16 pipeline generates on MLU590 with sequential CPU offload. The archived settings use 512 × 512, eight steps, guidance 7 and ControlNet strength 0.7.

## Evaluation

```sh
python3 evaluation/spatialgen_layout/evaluate_MLU590.py --model flux_1_layout_controlnet
```

The evaluator fetches the official SpatialGen test set and writes the output and RGB PSNR for scene 00000, frame 0 to `outputs/flux_1_layout_controlnet/`. [Fixture](../../../../evaluation/spatialgen_layout/README.md)

# TemporalNetXL on MLU590

TemporalNetXL edits a video frame by frame with SDXL. The two ControlNets use the previous generated frame and the Canny edges of the current input. MLU590 uses FP16, 20 Euler steps, guidance 5 and ControlNet scales 0.6 and 0.7. Idle components are offloaded to CPU memory. [TemporalNetXL weights](https://huggingface.co/CiaraRowles/controlnet-temporalnet-sdxl-1.0/tree/1ec451603dbca5ad0a1e2dd80db71dbaa308c073)

Use the shared `tianyi:mlu590-comfyui` image.

Example inputs · [road-motion.mp4](../../../models/temporalnet_xl/road-motion.mp4) · [road.jpg](../../../models/temporalnet_xl/road.jpg)

```sh
tianyi/platforms/MLU_590/temporalnet_xl/run.sh \
  --video /workspace/tianyi/models/temporalnet_xl/road-motion.mp4 \
  --initial-image /workspace/tianyi/models/temporalnet_xl/road.jpg \
  --prompt 'A winding road in a brightly colored cyberpunk landscape.' \
  --output /outputs/edited.mp4
```

Omit `--initial-image` to start from the first video frame.

```sh
python3 evaluation/loveu_tgve/evaluate_MLU590.py --model temporalnet_xl
```

The evaluation edits the first 17 frames of each of the same 15 videos used on A100. It reports CLIP alignment with the target caption from eight evenly spaced frames per output. [LOVEU-TGVE dataset](https://github.com/showlab/loveu-tgve-2023)

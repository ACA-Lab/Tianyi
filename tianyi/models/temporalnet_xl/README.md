# TemporalNetXL

Example inputs · [road-motion.mp4](road-motion.mp4) · [road.jpg](road.jpg)

```sh
tianyi/models/temporalnet_xl/run.sh --video /workspace/tianyi/models/temporalnet_xl/road-motion.mp4 \
  --initial-image /workspace/tianyi/models/temporalnet_xl/road.jpg \
  --prompt "A winding road in a brightly colored cyberpunk landscape." \
  --output /outputs/edited.mp4
```

Omit `--initial-image` to start from the first video frame. TemporalNetXL conditions each SDXL generation on the previous output frame and the current source frame's Canny edges. The archived A100 path used FP16, 20 steps, and ControlNet scales of 0.6 and 0.7. [Model](https://huggingface.co/CiaraRowles/controlnet-temporalnet-sdxl-1.0)

```sh
python3 evaluation/loveu_tgve/evaluate.py --model temporalnet_xl
```

The archived 15-clip run scored **0.19465897617240746** for target-caption CLIP alignment. The evaluation generates the first 17 frames of each clip and scores eight evenly spaced frames from each encoded video. [LOVEU-TGVE dataset](https://github.com/showlab/loveu-tgve-2023)

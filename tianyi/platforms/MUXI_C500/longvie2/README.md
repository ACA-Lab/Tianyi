# LongVie2 on MetaX C500

LongVie2 animates a starting image using a depth video and a pointmap video. The [A100 pipeline](../../../models/longvie2/infer.py) runs in BF16 with the Wan backbone and LongVie2 control weights. It produces 81 frames at 640 × 352 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads [LongVie2](https://huggingface.co/Vchitect/LongVie2) and [Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P).

Standalone inference defaults to 50 steps.

Example inputs · [sample-motion.json](../../../models/longvie2/sample-motion.json) · [sphere-start.png](../../../models/longvie2/sphere-start.png) · [sphere-depth.mp4](../../../models/longvie2/sphere-depth.mp4) · [sphere-tracks.mp4](../../../models/longvie2/sphere-tracks.mp4)

```sh
bash tianyi/platforms/MUXI_C500/longvie2/run.sh \
  --requests /workspace/tianyi/models/longvie2/sample-motion.json
```

## Evaluation

The [MOVi-A reconstruction benchmark](../../../../evaluation/movi_longvie2/README.md) uses 20 steps on both platforms. It measures how closely the generated clips follow the source videos across 15 scenes.

```sh
python3 -m evaluation.movi_longvie2.evaluate_MUXIC500
```

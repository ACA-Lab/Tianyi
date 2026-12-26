# LongVie2 on MetaX C500

LongVie2 animates a starting image using a depth video and a pointmap video. The [A100 pipeline](../../../models/longvie2/infer.py) runs in BF16 with the Wan backbone and LongVie2 control weights. It produces 81 frames at 640 × 352 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads [LongVie2](https://huggingface.co/Vchitect/LongVie2) and [Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P).

Put the image and both 81-frame control videos in `outputs/`. Save the [example request](../../../models/longvie2/README.md) as `outputs/requests.json`. Standalone inference defaults to 50 steps.

```sh
bash tianyi/platforms/MUXI_C500/longvie2/run.sh --requests /outputs/requests.json
```

## Evaluation

The [MOVi-A reconstruction benchmark](../../../../evaluation/movi_longvie2/README.md) uses 20 steps on both platforms. It measures how closely the generated clips follow the source videos across 15 scenes.

```sh
python3 -m evaluation.movi_longvie2.evaluate_MUXIC500
```

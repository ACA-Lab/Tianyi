# LCM SSD-1B on MetaX C500

LCM SSD-1B uses a consistency-trained U-Net to edit a source image in four
sampling steps. C500 uses the A100 pipeline with FP16 weights, a 1024 × 1024
Lanczos resize, strength 0.5, and guidance 1.0.
[LCM U-Net](https://huggingface.co/latent-consistency/lcm-ssd-1b/tree/ff2d932eab02098193f805f65e1c4a0322d8eb50) ·
[SSD-1B base weights](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/lcm_ssd_1b/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a pencil sketch" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_ssd_1b
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) grades 50
edits against their source images and instructions. The normalized Judge score
was **0.560** on C500 and **0.578** on A100.

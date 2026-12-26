# LCM-LoRA for SSD-1B on MetaX C500

LCM-LoRA lets SSD-1B edit a photo from a text instruction in a few steps.
The A100 and C500 runners fuse the adapter into the FP16 model on the CPU
and resize the RGB image to 1024 × 1024 with Lanczos. The LCM scheduler
uses a four-step schedule with strength 0.6 and guidance 1.0. This leaves
two denoising steps for each edit.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. The first run downloads the [SSD-1B weights](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)
and the [LCM-LoRA adapter](https://huggingface.co/latent-consistency/lcm-lora-ssd-1b/tree/857c372dbe0edd8af6255638a68d0d7ccb7a3d76).

Example input · [castle.jpg](../../../models/lcm_lora_ssd_1b/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lcm_lora_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_lora_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The edit is saved to `outputs/edit.png`.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_ssd_1b
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scores 50 edits
against the original images and instructions.

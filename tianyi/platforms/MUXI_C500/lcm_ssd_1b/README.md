# LCM SSD-1B on MetaX C500

LCM SSD-1B uses a distilled U-Net to edit an image from a text instruction.
C500 and A100 use Diffusers 0.36 with an FP16 U-Net and FP32 VAE decoding.
The pipeline resizes the RGB input to 1024 × 1024 with Lanczos and uses
four LCM steps, strength 0.5 and guidance 1.0.

[LCM U-Net](https://huggingface.co/latent-consistency/lcm-ssd-1b/tree/ff2d932eab02098193f805f65e1c4a0322d8eb50) ·
[SSD-1B base weights](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

Example input · [castle.jpg](../../../models/lcm_ssd_1b/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lcm_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_ssd_1b
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) grades 50
edits against their source images and instructions. The normalized Judge score
was **0.566** on C500 and **0.578** on A100.

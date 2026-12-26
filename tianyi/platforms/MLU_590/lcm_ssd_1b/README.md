# LCM SSD-1B on MLU590

This image editor uses the author's distilled LCM UNet with the FP16 SSD-1B
text encoders and VAE. The source is resized to 1024 × 1024 with Lanczos.
Sampling uses four LCM steps, strength 0.5 and guidance 1.0.
[LCM UNet](https://huggingface.co/latent-consistency/lcm-ssd-1b/tree/ff2d932eab02098193f805f65e1c4a0322d8eb50) · [SSD-1B base](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)

Example input · [castle.jpg](../../../models/lcm_ssd_1b/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/lcm_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/clay.png
```

The ImgEdit evaluator downloads the 50 benchmark inputs and scores the
generated images with the original slow image processor.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_ssd_1b
```

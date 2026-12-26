# SSD-1B LCM-LoRA on MLU590

The image editor fuses the LCM adapter into the FP16 Segmind SSD-1B base
before moving the pipeline to MLU. It resizes the RGB source to 1024 × 1024
with Lanczos and uses four LCM steps, strength 0.6 and guidance 1.0.
The runner downloads the [SSD-1B base](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b) and [LCM-LoRA adapter](https://huggingface.co/latent-consistency/lcm-lora-ssd-1b/tree/857c372dbe0edd8af6255638a68d0d7ccb7a3d76) on first use.

Example input · [castle.jpg](../../../models/lcm_lora_ssd_1b/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/lcm_lora_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_lora_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/clay.png
```

The ImgEdit evaluation downloads the 50 benchmark inputs and runs the
original judge with its slow image processor.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_ssd_1b
```

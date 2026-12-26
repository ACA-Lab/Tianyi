# LCM-LoRA for SSD-1B image-to-image

The A100 runner loads the frozen FP16 Segmind SSD-1B components and constructs the LCM scheduler from the base configuration. It fuses the released LoRA into the base on the CPU before placing the pipeline on the GPU. The source is converted to RGB and resized to 1024 × 1024 with Lanczos. Sampling requests four steps with strength 0.6, guidance 1.0 and the fixture's CUDA seed. The pipeline disables watermarking. [Target revision](https://huggingface.co/latent-consistency/lcm-lora-ssd-1b/tree/857c372dbe0edd8af6255638a68d0d7ccb7a3d76) · [Base revision](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lcm_lora_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_lora_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lcm_lora_ssd_1b
```

Archived run `M001067-edit-02` generated and scored all 50 images. Its ImgEdit Judge mean was **2.70/5 (0.54)**. The 22 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

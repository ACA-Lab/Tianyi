# LCM SSD-1B image-to-image

The A100 runner loads the frozen FP16 Segmind SSD-1B components and constructs the LCM scheduler from the base configuration. It replaces the base UNet with the released FP16 consistency UNet. The source is converted to RGB and resized to 1024 × 1024 with Lanczos. Sampling requests four steps with strength 0.5, guidance 1.0 and the fixture's CUDA seed. The pipeline disables watermarking. [Target revision](https://huggingface.co/latent-consistency/lcm-ssd-1b/tree/ff2d932eab02098193f805f65e1c4a0322d8eb50) · [Base revision](https://modelscope.cn/models/AI-ModelScope/SSD-1B/files?Revision=e4be14f16f4356a453d2f6c8fce52c575f5dbc8b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lcm_ssd_1b/run.sh \
  --image /workspace/tianyi/models/lcm_ssd_1b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lcm_ssd_1b
```

Archived run `M001069-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.89/5 (0.578)**. The 18 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

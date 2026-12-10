# FlexiAct

FlexiAct transfers the author's `rotate` action to an input image. The archived run used one A100 with BF16, 20 denoising steps and 49 frames at 720 × 480 and 8 fps. The launcher downloads the CogVideoX-5B-I2V base, RefAdapter and fixed action weights. [Author code](https://github.com/shiyi-zh0408/FlexiAct/tree/de9fe1d536732c4d1a384577b5ae54f8fc1730d7) · [FlexiAct weights](https://huggingface.co/shiyi0408/FlexiAct/tree/4a0e85e700659fc68c94224eaf06d0d05b98e027)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```bash
bash tianyi/models/flexiact/run.sh --image /workspace/tianyi/models/flexiact/kitchen-00.jpg \
    --prompt 'A yellow toy bulldozer on a table' --output /outputs/rotate.mp4
python3 -m evaluation.vbench_i2v.evaluate --model flexiact
```

The 15-pair VBench I2V run scored **0.800132904993149** across ten dimensions. All 15 pairs use the same rotate action. [VBench I2V](../../../evaluation/vbench_i2v/README.md)

# LTX 2.3 10Eros LoRA

Place a conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx_10eros/run.sh --image /workspace/tianyi/models/ltx_10eros/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_10eros/bear.mp4
```

The 10Eros delta adapter runs at strength 1.0 on LTX 2.3 Distilled 1.1. The A100 workflow encodes text on CPU and samples the BF16 denoiser for eight Euler ancestral CFG++ steps at CFG 1. Each image conditions a 512 × 768 clip of 121 frames at 24 fps with generated audio. [Adapter](https://huggingface.co/adrepale/LTX2.3-10Eros-LoRA/tree/848ca4a86cd8f8930b39f1a123d6d62f116c816a) · [Workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_10eros
```

All 15 archived clips decoded successfully. Their mean across the ten VBench I2V dimensions was **0.791082**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

# Helios-Distilled

Generate 33 frames at 448 × 256 and 16 fps with two steps in each of three pyramid stages, CFG 4 and the checkpoint's HeliosDMDScheduler. The A100 run used BF16, sequential CPU offload and a CPU random generator. [Checkpoint](https://huggingface.co/BestWishYsh/Helios-Distilled/tree/b991c0379a018f4de3227d95468237f56066f5bb) · [Generation settings](config.json)

```bash
bash tianyi/models/helios_distilled/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/helios_distilled/sample.mp4
```

All 15 VBench clips decoded. Their mean score across the 16 dimensions was **0.314385**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model helios_distilled
```

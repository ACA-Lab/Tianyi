# Helios-Base

Generate 33 frames at 448 × 256 and 16 fps with four steps, CFG 4 and the checkpoint's HeliosScheduler. The A100 run used BF16, sequential CPU offload and a CPU random generator. [Checkpoint](https://huggingface.co/BestWishYsh/Helios-Base/tree/5c50b6bc90eae9bd815d2a50b0c9877e3fd2cf88) · [Generation settings](config.json)

```bash
bash tianyi/models/helios_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/helios_base/sample.mp4
```

The archived A100 run scored **0.585538** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model helios_base
```

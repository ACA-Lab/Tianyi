# Helios-Mid

Generate 33 frames at 448 × 256 and 16 fps with two steps in each of three pyramid stages, CFG 4 and the checkpoint's HeliosScheduler. The A100 run used BF16, sequential CPU offload and a CPU random generator. [Checkpoint](https://huggingface.co/BestWishYsh/Helios-Mid/tree/477c55427ec0ea774bdebd0fbe736313cfc5a312) · [Generation settings](config.json)

```bash
bash tianyi/models/helios_mid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/helios_mid/sample.mp4
```

All 15 VBench clips decoded. Their mean score across the 16 dimensions was **0.302630**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model helios_mid
```

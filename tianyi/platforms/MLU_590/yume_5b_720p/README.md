# Yume-5B-720P on MLU590

[Yume](https://github.com/stdstu12/YUME/tree/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b) generates video from a still image and a motion prompt. This short VBench run uses the [A100 sampling settings](../../../models/yume_5b_720p/config.json) with four Euler steps in BF16. The sampler requests 33 frames at 832 × 480 and exports 29 frames at 16 fps.

## Inference

The runner downloads the [checkpoint](https://huggingface.co/stdstu123/Yume-5B-720P/tree/b117c778405246a0b932d7ec5873b01a4840da3a) on first use and writes `outputs/yume-5b.mp4`. The MLU sampler uses PyTorch SDPA and keeps the time projections in FP32.

Example input · [input.jpg](../../../models/yume_5b_720p/input.jpg)

```bash
bash tianyi/platforms/MLU_590/yume_5b_720p/run.sh \
  --image /workspace/tianyi/models/yume_5b_720p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 videos from fixed prompts and images with seeds 42–56. The mean over ten dimensions was **0.820575** on MLU590 and **0.860952** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model yume_5b_720p
```

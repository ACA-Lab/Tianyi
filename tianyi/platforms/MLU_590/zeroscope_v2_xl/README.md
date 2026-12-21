# Zeroscope v2 XL on MLU590

Zeroscope turns a text prompt into a three-second video. [576w](https://huggingface.co/cerspense/zeroscope_v2_576w) generates 24 frames at 576 × 320. [XL](https://huggingface.co/cerspense/zeroscope_v2_XL) refines the decoded frames at 1024 × 576. Both stages run in FP16 on one MLU590 and load their weights from Hugging Face.

## Inference

```bash
bash tianyi/platforms/MLU_590/zeroscope_v2_xl/run.sh --prompt 'A 3D model of a 1800s victorian house.' --seed 42 --output /outputs/zeroscope_v2_xl/house.mp4
```

The two stages use the [A100 settings](../../../models/zeroscope_v2_xl/config.json) and restart the CPU random generator with the same seed. The base runs 40 DPM-Solver steps at CFG 9. XL uses 30 steps, CFG 15 and strength 0.7. The final video is saved at 8 fps in `outputs/zeroscope_v2_xl/house.mp4`.

## VBench

```bash
python3 evaluation/vbench_t2v_100/evaluate_MLU590.py --model zeroscope_v2_xl
```

The evaluator uses the same [100 VBench prompts](../../../../evaluation/vbench_t2v_100/README.md) and seeds 42–141 as A100. It scores only the XL videos. See `outputs/zeroscope_v2_xl/vbench-mlu590/vbench_metrics.json` for all seven dimensions and the per-video scores. The primary metric is ViCLIP overall consistency.

# HunyuanVideo 1.5 Rapid AIO on MLU590

Rapid AIO v1 generates a 121-frame video from a text prompt. The runner downloads the [checkpoint](https://huggingface.co/Phr00t/HunyuanVideo-1.5-Rapid-AIO/tree/5235cdcd600d6a14367c4794d541dd90df22822c) and uses the [A100 workflow](../../../models/hunyuan_video15_rapid_aio/workflow.json) with six ER-SDE steps, the beta scheduler, shift 8 and guidance scale 1.

## Inference

Run from the repository root. The output is a 640 × 640 H.264 clip at 16 fps. On MLU590, each block of 256 queries attends to the full sequence.

```bash
bash tianyi/platforms/MLU_590/hunyuan_video15_rapid_aio/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/rapid.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips on MLU590 with seeds 42–56 and scores 16 dimensions on CPU.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video15_rapid_aio
```

# AnyFlow Wan 1.3B on MLU590

[AnyFlow Wan 1.3B](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers) generates videos in four FlowMap steps. The entry downloads the pinned BF16 checkpoint and shares the A100 settings of 832 × 480 output, 81 frames and 16 fps. The model runs on the MLU. Rotary position encoding and FlowMap scheduler arithmetic use CPU FP64, and each attention query block attends to the full key/value sequence.

## Inference

```sh
bash tianyi/platforms/MLU_590/anyflow_wan_13b/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model anyflow_wan_13b
```

The evaluator generates and scores the 15 VBench text-to-video fixtures.

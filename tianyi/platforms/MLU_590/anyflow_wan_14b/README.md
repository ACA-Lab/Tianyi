# AnyFlow Wan 14B on MLU590

[AnyFlow Wan 14B](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers/tree/ed91e001c08a88df8bbdc18f29b43b8078459627) is a text-to-video model. It uses the same four-step FlowMap schedule as A100 and generates 81 frames at 832 × 480 and 16 fps. The model stays on the MLU. Rotary position encoding and the scheduler retain their CPU FP64 arithmetic, and attention processes queries in blocks of 512.

## Inference

```sh
tianyi/platforms/MLU_590/anyflow_wan_14b/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model anyflow_wan_14b
```

The evaluator generates and scores the 15 VBench text-to-video fixtures.

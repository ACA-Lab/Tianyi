# Wan2.1-Fun-14B-Control on MLU590

[Wan2.1-Fun-14B-Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-Control) supports video generation with visual controls. This text-to-video run leaves the control inputs empty. It uses the [A100 checkpoint and settings](../../../models/wan21_fun_14b_control/config.json) and downloads the weights on first use.

## Inference

A single MLU590 generates 49 frames at 576 × 832. The sampler uses BF16, 50 FlowMatch Euler steps, guidance 6 and TeaCache. The pipeline receives `shift=3`, but FlowMatch Euler uses its own configured shift of 5 on both platforms. The launcher saves the video at 16 fps with CRF 10.

```sh
bash tianyi/platforms/MLU_590/wan21_fun_14b_control/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_fun_14b_control/swimmer.mp4
```

## VBench

The evaluation generates 15 clips with seeds 42–56 and averages all 16 dimension scores. The three CLIP dimensions run on the MLU. The other 13 run on CPU.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_14b_control
```

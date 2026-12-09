# Krea Realtime Video FP8 on MLU590

Krea Realtime Video generates short video clips from text. This launch path loads the public E4M3 checkpoint as BF16 and splits the 40 transformer blocks evenly across two MLU590 cards. A clip has 102 frames at 832 × 480 and 24 fps. The causal sampler uses nine blocks, five denoising steps and a three-frame KV cache.

## Inference

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/krea_realtime_video_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/krea.mp4
```

## Evaluation

```sh
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model krea_realtime_video_fp8
```

Set `MLU_CARD` to select the scoring card. The 15-clip VBench run scored 0.744639 on MLU590 and 0.709671 on A100. The archives record matching generation parameters and the same 16 VBench dimensions. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

The patch to Krea AI's code is distributed under its upstream CC BY-NC-SA 4.0 license. [Krea AI source and license](https://github.com/krea-ai/realtime-video/tree/acf4b7b4e1a3049a0e04782e751d12203334038d)

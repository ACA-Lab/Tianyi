# HunyuanVideo FP8 on two MLU590 cards

[HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo/tree/e748c73ac064728bf6bd15b1cdb8161e55a4f331) generates a 1280 × 720 video from a prompt. The FP8 transformer runs on two cards with Ulysses sequence parallelism. Each card processes half the image tokens and keeps a copy of the text tokens.

## Inference

The launcher downloads the FP8 checkpoint, scale map, VAE and text encoders from the [pinned Hugging Face revisions](../../../models/hunyuan_video_fp8/config.json). For a new shared `HF_HOME`, run `python3 -m scripts.build_mlu590_sincos` once on an A100 to prepare the noise tables.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/hunyuan_video_fp8/run.sh \
    --prompt 'A train crosses a bridge' --seed 42 --output /outputs/train.mp4
```

The sampler runs 50 steps with flow shift 7 and embedded guidance 6. It saves 17 frames at 24 fps.

## VBench

```bash
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video_fp8
```

The evaluator generates one clip per prompt with seeds 42–56. It runs the 16 VBench judges on CPU in the same image and reports their mean. This short-clip evaluation uses the A100 run's 15 prompts.

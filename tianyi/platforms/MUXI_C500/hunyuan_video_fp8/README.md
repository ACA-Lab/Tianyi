# HunyuanVideo FP8 on MetaX C500

HunyuanVideo generates video from text. This two-card [A100 configuration](../../../models/hunyuan_video_fp8/config.json) uses Ulysses degree 2, ring degree 1 and 50 reverse-flow steps with shift 7, CFG 1 and embedded guidance 6. The C500 loader applies the author's FP8 scales once to 320 weights in BF16. The text encoders and VAE run in FP16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500). Set `MUXI_RENDER_DEVICES` to two comma-separated render nodes in the same device group. The first run downloads the [FP8 model, scales and VAE](https://huggingface.co/tencent/HunyuanVideo), [Llama encoder](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) and [CLIP encoder](https://huggingface.co/openai/clip-vit-large-patch14).

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_fp8/run.sh \
  --prompt 'A train crosses a bridge' --seed 42 --output /outputs/train.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses the same 17-frame proxy as A100. It generates one 1280 × 720 clip at 24 fps for each of 15 prompts with seeds 42 through 56, then scores the clips on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_fp8
```

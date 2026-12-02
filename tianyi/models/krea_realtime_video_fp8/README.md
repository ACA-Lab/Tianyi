# Krea Realtime Video FP8

The recorded run used two A100 40 GB GPUs. It loaded the 14B E4M3 checkpoint into bfloat16 and split its 40 transformer blocks evenly. The text encoder and VAE decoder ran on the second GPU. Each 832 × 480 clip contains 102 frames at 24 fps, generated in nine blocks with five denoising steps and a three-frame KV cache. SageAttention, FlashAttention 2 and FlashAttention 3 were inactive in this run. [Checkpoint](https://huggingface.co/6chan/krea-realtime-video-fp8/tree/f0c953ceb1b3201d67cf8e30d9ec072410410eab) · [Sampling parameters and dependencies](config.json)

From the repository root, generate one video or run the 15-video VBench evaluation. `GPU_ID` selects the two visible GPUs in order and defaults to `0,1`. Scoring uses the first selected GPU. The first run downloads the 14B base transformer and Wan VAE, T5 and tokenizer alongside the FP8 target.

```bash
GPU_ID=0,1 bash tianyi/models/krea_realtime_video_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/krea_realtime_video_fp8/swimmer.mp4
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model krea_realtime_video_fp8
```

The archived 16-dimension VBench mean is **0.709671**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

Krea AI publishes the upstream `realtime-video` code under CC BY-NC-SA 4.0. The included A100 patch adapts its model loading, device selection, resolution-dependent cache sizing and zero-padding handling. The patch to that code is provided under the same license. The Docker build retains the upstream license. [Krea AI source](https://github.com/krea-ai/realtime-video/tree/acf4b7b4e1a3049a0e04782e751d12203334038d) · [License](https://github.com/krea-ai/realtime-video/blob/acf4b7b4e1a3049a0e04782e751d12203334038d/LICENSE.md) · [A100 patch](../../../dockerfiles/krea-a100.patch)

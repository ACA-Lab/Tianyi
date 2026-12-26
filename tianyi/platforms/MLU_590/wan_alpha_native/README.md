# Wan-Alpha on MLU590

[Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha) generates a video with
a transparent background. The native pipeline loads Wan2.1 T2V 14B, the
Wan-Alpha DoRA and decoder, and LightX2V from the [pinned revisions](../../../models/wan_alpha_native/config.json).

## Inference

One MLU590 runs the full sequence with the same padding as four A100s.
UniPC takes four steps with shift 5 and guidance 1. For the initial noise,
copy the shared `$HF_HOME/tianyi/a100-sincos` directory to the MLU host.
To create it once, run `python3 -m scripts.build_mlu590_sincos` on an A100 with CUDA 12.4.

```bash
bash tianyi/platforms/MLU_590/wan_alpha_native/run.sh --prompt 'a person swimming in ocean' \
    --seed 42 --output /outputs/swimmer.mp4
```

`outputs/swimmer.rgba_frames.zip` contains 49 transparent frames at 848 × 480.
The MP4 shows them on a gray background at 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_alpha_native
```

[VBench](../../../../evaluation/vbench_t2v) scores the MP4 previews on CPU.
It uses 15 prompts with seeds 42–56 and averages the 16 dimension scores.

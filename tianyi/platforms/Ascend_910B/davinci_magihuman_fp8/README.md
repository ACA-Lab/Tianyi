# daVinci-MagiHuman FP8

Generate a four-second 448 × 256 clip with audio (101 frames at 25 fps).

```bash
tianyi/platforms/Ascend_910B/davinci_magihuman_fp8/run.sh \
    --prompt "Two people talk at a cafe table." --seed 42 --output /outputs/cafe.mp4
```

The first run downloads the [distilled weights](https://huggingface.co/SanDiegoDude/daVinci-MagiHuman-FP8)
and video VAEs from Hugging Face, plus T5Gemma and Stable Audio Open from ModelScope.

Run the 15-clip VBench evaluation with the same eight-step preset.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model davinci_magihuman_fp8
```
